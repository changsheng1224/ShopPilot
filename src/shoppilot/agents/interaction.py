"""Shared conversation and result handling for tool-using specialists."""

import json
from collections.abc import Iterator

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, JsonValue

from shoppilot.agents.base import SpecialistContext, SpecialistResult
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.multi_agent import AgentDomain, SubtaskOutput, SubtaskSlot, SubtaskStatus
from shoppilot.contracts.pricing import CheckoutDraft
from shoppilot.contracts.tools import ToolResult
from shoppilot.guardrails.input_guard import wrap_untrusted_text
from shoppilot.llm import ToolCallProposal


class SpecialistTurn:
    def __init__(
        self,
        context: SpecialistContext,
        domain: AgentDomain,
        instructions: str,
        previous: dict[str, JsonValue],
    ) -> None:
        self.context = context
        self.slot = context.tools.slot
        if self.slot.domain != domain or self.slot.status not in ("active", "awaiting_user"):
            raise ValueError("Specialist requires an open slot in its own domain.")
        if "pending_proposal" in self.slot.domain_state:
            raise ValueError("A saved write must resume at the commit node.")
        data = {
            "goal": context.spec.goal,
            "shared_facts": context.spec.shared_facts,
            "user_id": context.tools.actor_user_id,
            "order_id": self.slot.order_id,
            "previous": previous,
        }
        self.messages: list[BaseMessage] = [
            SystemMessage(content=instructions),
            HumanMessage(
                content=wrap_untrusted_text("tool_fact", json.dumps(data, ensure_ascii=False))
            ),
            HumanMessage(content=context.buyer_message),
        ]
        specs = context.tools.tool_specs()
        self.bound = context.model.bind_tools(specs)
        self.allowed = frozenset(spec.name for spec in specs)
        self.amounts: set[int] = set()
        self.facts: dict[str, JsonValue] = {}

    def decide[T: BaseModel](
        self, instructions: str, schema: type[T], *, buyer_only: bool = False
    ) -> T:
        inputs = [HumanMessage(content=self.context.buyer_message)] if buyer_only else self.messages
        reply = self.context.model.bind_tools(()).invoke(
            [SystemMessage(content=instructions), *inputs], response_schema=schema
        )
        if reply.tool_calls:
            for call in reply.tool_calls:
                self.context.tools.reject_unbound(call)
            raise ShopPilotDomainError(
                ErrorCode.TOOL_NOT_ALLOWED_IN_STATE, "提取办理意图时不允许调用工具。"
            )
        return reply.parse_structured(schema)

    def tool_calls(self) -> Iterator[ToolCallProposal]:
        while self.context.tools.remaining:
            calls = self._checked_calls()
            if not calls:
                return
            for call in calls:
                if not self.context.tools.remaining:
                    return
                yield call

    def _checked_calls(self) -> tuple[ToolCallProposal, ...]:
        calls = self.bound.invoke(self.messages).tool_calls
        refused = None
        for call in calls:
            if call.name not in self.allowed:
                # Audit every foreign proposal, including a sibling of a legitimate write.
                result = self.context.tools.prepare(call)
                if not isinstance(result, ToolResult) or result.ok:
                    raise RuntimeError("Specialist binding and dispatch permissions disagree.")
                refused = result
        if refused is not None:
            raise ShopPilotDomainError(
                refused.error_code or ErrorCode.TOOL_NOT_ALLOWED_IN_STATE, "当前请求无法执行。"
            )
        return calls

    def read(self, call: ToolCallProposal) -> ToolResult:
        result = self.context.tools.prepare(call)
        if isinstance(result, SubtaskSlot):
            raise ValueError("Unexpected write proposal during a lookup.")
        if not result.ok:
            raise ShopPilotDomainError(
                result.error_code or ErrorCode.INVALID_STATE,
                result.policy_notice or "当前操作未获准，请核对后重试。",
            )
        self.amounts.update(
            self.context.tools.output_facts(call, result).extra_allowed_amounts_cents
        )
        wire = result.model_dump(mode="json")["facts"]
        self.messages.append(
            HumanMessage(
                content=wrap_untrusted_text(
                    "tool_fact", json.dumps({call.name: wire}, ensure_ascii=False)
                )
            )
        )
        return result

    def finish(
        self,
        status: SubtaskStatus,
        text: str,
        *,
        state: dict[str, JsonValue] | None = None,
        checkout: CheckoutDraft | None = None,
        error: ErrorCode | None = None,
    ) -> SpecialistResult:
        self.facts["injection_risk"] = self.context.tools.injection_risk
        slot = self.slot.model_copy(
            update={
                "status": status,
                "domain_state": self.slot.domain_state if state is None else state,
            }
        )
        return SpecialistResult(
            slot,
            SubtaskOutput(
                subtask_id=slot.subtask_id,
                domain=slot.domain,
                status=status,
                structured_facts=self.facts,
                user_action_needed=text if status == "awaiting_user" else None,
                draft_message=text,
                allowed_amounts_cents=tuple(sorted(self.amounts)),
                checkout_draft=checkout,
                error_code=error,
            ),
        )
