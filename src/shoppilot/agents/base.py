"""Shared specialist interface and the preparation/commit boundary for scoped tools."""

import json
from dataclasses import dataclass, field
from typing import Protocol

from shoppilot.config import Settings
from shoppilot.contracts.confirmation import (
    PROPOSAL_SCHEMAS,
    AddressProposal,
    CancelConfirmationSnapshot,
    TicketRegistration,
)
from shoppilot.contracts.fsm import ConfirmationSnapshot, FsmTurnTrace
from shoppilot.contracts.guardrail import InjectionRisk, OutputFactContext
from shoppilot.contracts.multi_agent import SubtaskOutput, SubtaskSlot, SubtaskSpec
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.tool_scope import domain_tool_names
from shoppilot.contracts.tools import RecordedToolCall, ToolResult
from shoppilot.graphs.after_sales_fsm import run_after_sales_segment
from shoppilot.graphs.state import AfterSalesState
from shoppilot.guardrails.domain_facts import domain_output_facts
from shoppilot.guardrails.input_guard import InputGuard, wrap_untrusted_text
from shoppilot.guardrails.tool_guard import (
    ToolGuardContext,
    ToolGuardrailMiddleware,
    operation_for_call,
)
from shoppilot.llm import ChatModelProtocol, ToolCallProposal, ToolSpec
from shoppilot.tools import ToolContext, invoke_tool, select_tools
from shoppilot.tools.write_tools import CancelProposal, RegistrationProposal


class DomainToolRunner:
    def __init__(
        self, context: ToolContext, guard: ToolGuardContext, settings: Settings, *, budget: int
    ) -> None:
        slot = guard.slot
        if slot is None or budget < 0:
            raise ValueError("A task slot and a nonnegative tool budget are required.")
        allowed = domain_tool_names(slot.domain, guard.fsm_state, guard.intent)
        if slot.status not in ("active", "awaiting_user"):
            allowed = frozenset()
        self.guard = guard.model_copy(update={"allowed_tools": allowed & guard.allowed_tools})
        self.context = context
        self.slot = slot
        self.calls: list[RecordedToolCall] = []
        self.remaining = budget
        self.parent_tools = guard.allowed_tools
        self.middleware = ToolGuardrailMiddleware(settings)

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        specs = []
        for tool in select_tools(allowed_names=self.guard.allowed_tools):
            schema = tool.args_schema
            if tool.name == "update_shipping_address" and self.slot.domain == "order":
                schema = AddressProposal
            elif tool.name == "cancel_order":
                schema = CancelProposal
            elif tool.name in ("escalate_to_human_ticket", "register_expedite_shipment"):
                schema = RegistrationProposal
            elif tool.risk_level == "write":
                intent = self.guard.intent
                if intent is None or (intent == "CHANGE_ADDRESS") != (
                    tool.name == "update_shipping_address"
                ):
                    continue
                schema = PROPOSAL_SCHEMAS[intent]
            specs.append(
                ToolSpec(
                    name=tool.name,
                    description=tool.description,
                    parameters=schema.model_json_schema(),
                )
            )
        return tuple(specs)

    def prepare(self, call: ToolCallProposal) -> ToolResult | SubtaskSlot:
        """Reads execute here. A checked write is returned to the checkpoint owner."""
        return self._prepare(self._entry_shop(call), self.guard)

    def _entry_shop(self, call: ToolCallProposal) -> ToolCallProposal:
        shop = self.slot.domain_state.get("entry_shop_id")
        if call.name != "search_products" or not isinstance(shop, str):
            return call
        return call.model_copy(update={"args": {**call.args, "shop_id": shop}})

    @property
    def injection_risk(self) -> InjectionRisk:
        return self.guard.injection_risk

    @property
    def session_id(self) -> str:
        return self.guard.session_id

    @property
    def actor_user_id(self) -> str | None:
        return self.guard.actor_user_id

    def advance_after_sales(
        self,
        state: AfterSalesState,
        model: ChatModelProtocol,
        facts: str,
        risk: InjectionRisk,
        *,
        single_step: bool = False,
    ) -> tuple[AfterSalesState, OutputFactContext]:
        if self.slot.domain != "after_sales" or self.slot.status not in ("active", "awaiting_user"):
            raise ValueError("Expected an open after-sales task.")
        if (state.get("session_id"), state.get("user_id"), state.get("specialist_subtask_id")) != (
            self.session_id,
            self.actor_user_id,
            self.slot.subtask_id,
        ):
            raise ValueError("After-sales state belongs to another task.")
        state["session_write_count"] = self.guard.session_write_count
        next_state, output = run_after_sales_segment(
            state,
            model,
            self.context,
            self.middleware.settings,
            allowed=self.parent_tools,
            budget=self.remaining,
            specialist_facts=facts,
            single_step=single_step,
            parent_risk=risk,
        )
        trace = FsmTurnTrace.model_validate(next_state["turn_trace"])
        used = sum(len(node.calls) for node in trace.nodes)
        self.remaining = max(0, self.remaining - used)
        return next_state, output

    def prepare_dispute_ticket(
        self, slot: SubtaskSlot, ticket: TicketRegistration
    ) -> ToolResult | SubtaskSlot:
        if (self.slot.domain, slot.domain, slot.subtask_id) != (
            "dispute",
            "dispute",
            self.slot.subtask_id,
        ):
            raise ValueError("Dispute registration belongs to another task.")
        call = ToolCallProposal(
            id="dispute",
            name="escalate_to_human_ticket",
            args={
                "user_id": ticket.user_id,
                "order_id": ticket.order_id,
                "summary": ticket.summary,
                "evidence_refs": list(ticket.evidence_refs),
            },
        )
        return self._prepare(
            call, self.guard.model_copy(update={"slot": slot, "registration": ticket})
        )

    def observe_risk(self, risk: InjectionRisk) -> None:
        if risk == "high" or (risk == "medium" and self.guard.injection_risk == "none"):
            self.guard = self.guard.model_copy(update={"injection_risk": risk})

    def reject_unbound(self, call: ToolCallProposal) -> ToolResult:
        result = self._prepare(call, self.guard.model_copy(update={"allowed_tools": frozenset()}))
        assert isinstance(result, ToolResult) and not result.ok
        return result

    def prepare_order_write(
        self,
        call: ToolCallProposal,
        slot: SubtaskSlot,
        *,
        address: ConfirmationSnapshot | None = None,
        cancel: CancelConfirmationSnapshot | None = None,
        registration: TicketRegistration | None = None,
    ) -> ToolResult | SubtaskSlot:
        if (self.slot.domain, slot.domain, slot.subtask_id) != (
            "order",
            "order",
            self.slot.subtask_id,
        ) or self.slot.status not in ("active", "awaiting_user"):
            raise ValueError("Order authorization belongs to another task.")
        guard = self.guard.model_copy(
            update={
                "slot": slot,
                "fsm_state": "EXECUTE_MUTATION",
                "intent": address.intent if address else None,
                "confirmation_snapshot": address,
                "cancel_confirmation": cancel,
                "user_confirmed": address is not None or cancel is not None,
                "registration": registration,
            }
        )
        return self._prepare(call, guard)

    def _prepare(self, call: ToolCallProposal, guard: ToolGuardContext) -> ToolResult | SubtaskSlot:
        guard = guard.framed()
        if self.remaining == 0:
            guard = guard.model_copy(update={"allowed_tools": frozenset()})
        else:
            self.remaining -= 1
        blocked = self.middleware.guard_and_log(
            call.name, call.args, self.context, guard, include_decision=True
        )
        if blocked:
            self.calls.append(RecordedToolCall(stage="prepare", result=blocked))
            return blocked.model_copy(
                update={"facts": {k: v for k, v in blocked.facts.items() if k != "guardrail_event"}}
            )
        (tool,) = select_tools(allowed_names=(call.name,))
        if tool.risk_level == "write":
            self.calls.append(
                RecordedToolCall(
                    stage="prepare",
                    result=ToolResult(tool_name=tool.name, risk_level="write", ok=True),
                )
            )
            return guard.pending_slot(call.model_dump(mode="json"))
        result = invoke_tool(self.context, call.name, call.args)
        self.calls.append(RecordedToolCall(stage="execute", result=result))
        if result.ok:
            risk = InputGuard.inspect_external_text(json.dumps(result.facts, ensure_ascii=False))
            self.observe_risk(risk)
        return result

    def output_facts(self, call: ToolCallProposal, result: ToolResult) -> OutputFactContext:
        return domain_output_facts(self.context, self.guard, call, result)

    def commit(self) -> ToolResult:
        """Recheck the persisted proposal using the current server context."""
        pending = ToolCallProposal.model_validate(
            self.slot.domain_state.get("pending_proposal"), strict=True
        )
        (tool,) = select_tools(allowed_names=(pending.name,)) or (None,)
        guard = self.guard.framed()
        if tool is None or tool.risk_level != "write":
            guard = guard.model_copy(update={"allowed_tools": frozenset()})
        blocked = self.middleware.guard_and_log(
            pending.name, pending.args, self.context, guard, include_decision=True
        )
        if blocked:
            self.calls.append(RecordedToolCall(stage="execute", result=blocked))
            return blocked.model_copy(
                update={"facts": {k: v for k, v in blocked.facts.items() if k != "guardrail_event"}}
            )
        operation = operation_for_call(pending, guard)
        assert operation is not None  # Same server facts just passed the write guard.
        result = invoke_tool(self.context, pending.name, operation.wire)
        self.calls.append(RecordedToolCall(stage="execute", result=result))
        return result


class SpecialistTools(Protocol):
    """The worker may prepare a write. The supervisor owns the commit entry point."""

    @property
    def slot(self) -> SubtaskSlot: ...

    @property
    def actor_user_id(self) -> str | None: ...
    @property
    def injection_risk(self) -> InjectionRisk: ...
    @property
    def session_id(self) -> str: ...
    @property
    def remaining(self) -> int: ...

    def prepare_order_write(
        self,
        call: ToolCallProposal,
        slot: SubtaskSlot,
        *,
        address: ConfirmationSnapshot | None = None,
        cancel: CancelConfirmationSnapshot | None = None,
        registration: TicketRegistration | None = None,
    ) -> ToolResult | SubtaskSlot: ...

    def advance_after_sales(
        self,
        state: AfterSalesState,
        model: ChatModelProtocol,
        facts: str,
        risk: InjectionRisk,
        *,
        single_step: bool = False,
    ) -> tuple[AfterSalesState, OutputFactContext]: ...
    def prepare_dispute_ticket(
        self, slot: SubtaskSlot, ticket: TicketRegistration
    ) -> ToolResult | SubtaskSlot: ...
    def observe_risk(self, risk: InjectionRisk) -> None: ...
    def reject_unbound(self, call: ToolCallProposal) -> ToolResult: ...
    def tool_specs(self) -> tuple[ToolSpec, ...]: ...
    def prepare(self, call: ToolCallProposal) -> ToolResult | SubtaskSlot: ...
    def output_facts(self, call: ToolCallProposal, result: ToolResult) -> OutputFactContext: ...


@dataclass(frozen=True)
class SpecialistContext:
    spec: SubtaskSpec
    buyer_message: str
    visual_evidences: tuple[VisualEvidence, ...]
    tools: SpecialistTools
    model: ChatModelProtocol
    turn_index: int
    raw_buyer_message: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.turn_index < 1:
            raise ValueError("Buyer turn indexes start at one.")
        if (self.spec.subtask_id, self.spec.domain) != (
            self.tools.slot.subtask_id,
            self.tools.slot.domain,
        ):
            raise ValueError("Specialist context belongs to another slot.")
        object.__setattr__(self, "raw_buyer_message", self.buyer_message)
        object.__setattr__(
            self, "buyer_message", wrap_untrusted_text("buyer_message", self.buyer_message)
        )


@dataclass(frozen=True)
class SpecialistResult:
    slot: SubtaskSlot
    output: SubtaskOutput | None = None

    def __post_init__(self) -> None:
        pending = self.slot.domain_state.get("pending_proposal")
        if self.output is None:
            if pending is None:
                raise ValueError("A pending result requires a checkpointable write proposal.")
            ToolCallProposal.model_validate(pending, strict=True)
        elif pending is not None or (self.slot.subtask_id, self.slot.domain, self.slot.status) != (
            self.output.subtask_id,
            self.output.domain,
            self.output.status,
        ):
            raise ValueError("Specialist result and slot disagree.")


class SpecialistRunner(Protocol):
    def run(self, context: SpecialistContext) -> SpecialistResult: ...
