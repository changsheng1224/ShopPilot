"""Shared specialist interface and the preparation/commit boundary for scoped tools."""

from dataclasses import dataclass
from typing import Protocol

from shoppilot.config import Settings
from shoppilot.contracts.confirmation import PROPOSAL_SCHEMAS
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.multi_agent import SubtaskOutput, SubtaskSlot, SubtaskSpec
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.tool_scope import domain_tool_names
from shoppilot.contracts.tools import ToolResult
from shoppilot.guardrails.domain_facts import domain_output_facts
from shoppilot.guardrails.input_guard import wrap_untrusted_text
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
        self.remaining = budget
        self.middleware = ToolGuardrailMiddleware(settings)

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        specs = []
        for tool in select_tools(allowed_names=self.guard.allowed_tools):
            schema = tool.args_schema
            if tool.name == "cancel_order":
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
        guard = self.guard
        if self.remaining == 0:
            guard = guard.model_copy(update={"allowed_tools": frozenset()})
        else:
            self.remaining -= 1
        blocked = self.middleware.guard_and_log(call.name, call.args, self.context, guard)
        if blocked:
            return blocked
        (tool,) = select_tools(allowed_names=(call.name,))
        if tool.risk_level == "write":
            return guard.pending_slot(call.model_dump(mode="json"))
        return invoke_tool(self.context, call.name, call.args)

    def output_facts(self, call: ToolCallProposal, result: ToolResult) -> OutputFactContext:
        return domain_output_facts(self.context, self.guard, call, result)

    def commit(self) -> ToolResult:
        """Recheck the persisted proposal using the current server context."""
        pending = ToolCallProposal.model_validate(
            self.slot.domain_state.get("pending_proposal"), strict=True
        )
        (tool,) = select_tools(allowed_names=(pending.name,)) or (None,)
        guard = self.guard
        if tool is None or tool.risk_level != "write":
            guard = guard.model_copy(update={"allowed_tools": frozenset()})
        blocked = self.middleware.guard_and_log(pending.name, pending.args, self.context, guard)
        if blocked:
            return blocked
        operation = operation_for_call(pending, guard)
        assert operation is not None  # Same server facts just passed the write guard.
        return invoke_tool(self.context, pending.name, operation.wire)


class SpecialistTools(Protocol):
    """The worker may prepare a write. The supervisor owns the commit entry point."""

    @property
    def slot(self) -> SubtaskSlot: ...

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

    def __post_init__(self) -> None:
        if (self.spec.subtask_id, self.spec.domain) != (
            self.tools.slot.subtask_id,
            self.tools.slot.domain,
        ):
            raise ValueError("Specialist context belongs to another slot.")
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
