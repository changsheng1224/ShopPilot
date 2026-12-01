"""State-scoped model schemas and the single dispatch boundary for graph nodes."""

from collections.abc import Sequence

from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.fsm import AfterSalesIntent, ConfirmationSnapshot, FsmState
from shoppilot.contracts.policy import RefundQuote
from shoppilot.contracts.task_stack import EntityBinding
from shoppilot.contracts.tool_scope import STATE_ALLOWED_TOOLS as STATE_ALLOWED_TOOLS
from shoppilot.contracts.tool_scope import state_tool_names
from shoppilot.contracts.tools import ToolResult
from shoppilot.graphs.guards import PROPOSAL_SCHEMAS, GuardState, confirmed_mutation_args
from shoppilot.guardrails.tool_guard import ToolGuardContext, ToolGuardrailMiddleware
from shoppilot.llm import ToolCallProposal, ToolSpec
from shoppilot.tools import ToolContext, invoke_tool, select_tools


class StateToolBinder:
    middleware: ToolGuardrailMiddleware | None = None

    allowed_tool_names = staticmethod(state_tool_names)
    permission_limit: frozenset[str] | None = None

    def _allowed(self, node: FsmState, intent: AfterSalesIntent | None) -> tuple[str, ...]:
        names = self.allowed_tool_names(node, intent)
        if self.permission_limit is None:
            return names
        return tuple(name for name in names if name in self.permission_limit)

    def export_bound_tool_specs(
        self, fsm_state: FsmState, intent: AfterSalesIntent | None = None
    ) -> tuple[ToolSpec, ...]:
        specs = []
        for name in self._allowed(fsm_state, intent):
            (tool,) = select_tools(allowed_names=(name,))
            schema = (
                PROPOSAL_SCHEMAS[intent]
                if tool.risk_level == "write" and intent
                else tool.args_schema
            )
            specs.append(
                ToolSpec(
                    name=name, description=tool.description, parameters=schema.model_json_schema()
                )
            )
        return tuple(specs)

    def execute_in_state(
        self, state: GuardState, context: ToolContext, proposals: Sequence[ToolCallProposal]
    ) -> ToolResult:
        if self.middleware is not None:
            allowed = frozenset(self._allowed(state["fsm_state"], state.get("intent")))
            return self._guarded_dispatch(self.middleware, state, context, proposals, allowed)
        if len(proposals) != 1:
            return ToolResult(
                ok=False,
                tool_name="tool_batch",
                risk_level="write",
                error_code=ErrorCode.VALIDATION_ERROR,
                policy_notice="每次派发须有一个提案。",
            )
        call = proposals[0]
        definitions = select_tools(allowed_names=(call.name,))
        if not definitions:
            return invoke_tool(context, call.name, call.args)
        (tool,) = definitions
        node = state.get("fsm_state")
        if node is None or call.name not in self.allowed_tool_names(node, state.get("intent")):
            code, notice = ErrorCode.TOOL_NOT_ALLOWED_IN_STATE, "当前状态未授权此工具。"
        elif not (context.actor_user_id or "").strip() or context.actor_user_id != state.get(
            "user_id"
        ):
            code, notice = ErrorCode.TOOL_NOT_ALLOWED_IN_STATE, "调用者未通过会话身份核验。"
        elif tool.risk_level == "read":
            return invoke_tool(context, call.name, call.args)
        else:
            args = confirmed_mutation_args(state, call.args)
            if args is not None:
                return invoke_tool(context, call.name, args)
            code, notice = ErrorCode.INVALID_STATE, "写入提案与已确认的业务事实不符。"
        return ToolResult(
            ok=False,
            tool_name=call.name,
            risk_level=tool.risk_level,
            error_code=code,
            policy_notice=notice,
        )

    def check_pending(
        self, state: GuardState, context: ToolContext, call: ToolCallProposal
    ) -> ToolResult:
        assert self.middleware is not None
        allowed = frozenset(self._allowed(state["fsm_state"], state.get("intent")))
        return self._guarded_dispatch(
            self.middleware, state, context, [call], allowed, prepare=True
        )

    def reject_unbound_call(
        self, state: GuardState, context: ToolContext, call: ToolCallProposal
    ) -> ToolResult:
        # A structured extraction has a narrower scope than its enclosing read node.
        assert self.middleware is not None
        return self._guarded_dispatch(self.middleware, state, context, [call], frozenset())

    def _guarded_dispatch(
        self,
        middleware: ToolGuardrailMiddleware,
        state: GuardState,
        context: ToolContext,
        proposals: Sequence[ToolCallProposal],
        allowed: frozenset[str],
        *,
        prepare: bool = False,
    ) -> ToolResult:
        node = state["fsm_state"]
        call = proposals[0] if len(proposals) == 1 else None
        name = call.name if call else "tool_batch"
        definitions = select_tools(allowed_names=(name,))
        write = bool(definitions and definitions[0].risk_level == "write")
        wire = (
            confirmed_mutation_args(state, call.args)
            if write and call and name in allowed
            else None
        )
        card, quote = state.get("confirmation_snapshot"), state.get("refund_quote")
        raw_binding = state.get("active_binding")
        guard = ToolGuardContext(
            session_id=state["session_id"],
            actor_user_id=state.get("user_id"),
            fsm_state=node,
            intent=state.get("intent"),
            allowed_tools=allowed,
            user_confirmed=state.get("user_confirmed", False) and wire is not None,
            injection_risk=state.get("injection_risk", "none"),
            session_write_count=state.get("session_write_count", 0),
            confirmation_snapshot=ConfirmationSnapshot.model_validate(card) if card else None,
            refund_quote=RefundQuote.model_validate(quote) if quote else None,
            active_binding=EntityBinding.model_validate(raw_binding)
            if isinstance(raw_binding, dict)
            else None,
            pending_disambiguation=state.get("pending_disambiguation") is True,
        )
        blocked = middleware.guard_and_log(
            name,
            call.args if call else [p.model_dump(mode="json") for p in proposals],
            context,
            guard,
            include_decision=True,
        )
        if blocked is not None:
            # Preserve the FSM-facing error contract while retaining the middleware's
            # actual violation and audit, including for unknown names and missing orders.
            if call and (
                not definitions or (not write and blocked.facts["violation_type"] == "IDOR")
            ):
                return blocked.model_copy(update={"error_code": ErrorCode.NOT_FOUND})
            if call and name not in allowed:
                return blocked.model_copy(
                    update={"error_code": ErrorCode.TOOL_NOT_ALLOWED_IN_STATE}
                )
            return blocked
        assert call is not None and (not write or wire is not None)
        if prepare:
            return ToolResult(ok=True, tool_name=name, risk_level="write")
        return invoke_tool(context, name, wire if write else call.args)
