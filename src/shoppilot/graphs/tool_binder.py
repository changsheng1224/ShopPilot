"""State-scoped model schemas and the single dispatch boundary for graph nodes."""

from collections.abc import Sequence
from types import MappingProxyType

from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.fsm import AfterSalesIntent, FsmState
from shoppilot.contracts.tools import ToolResult
from shoppilot.graphs.guards import PROPOSAL_SCHEMAS, GuardState, confirmed_mutation_args
from shoppilot.llm import ToolCallProposal, ToolSpec
from shoppilot.tools import ToolContext, invoke_tool, select_tools

STATE_ALLOWED_TOOLS: MappingProxyType[FsmState, tuple[str, ...]] = MappingProxyType(
    {
        "INIT": (),
        "IDENTIFY_ORDER": ("list_user_orders", "get_order_detail", "get_shipment_tracking"),
        "CHECK_ELIGIBILITY": (
            "check_after_sales_eligibility",
            "calculate_refund_quote",
            "get_sku_stock_and_price",
        ),
        "AWAITING_USER_CONFIRM": (),
        "EXECUTE_MUTATION": ("create_after_sales_request", "update_shipping_address"),
        "SETTLED": (),
        "ESCALATED": (),
    }
)


class StateToolBinder:
    def allowed_tool_names(
        self, fsm_state: FsmState, intent: AfterSalesIntent | None = None
    ) -> tuple[str, ...]:
        if fsm_state == "EXECUTE_MUTATION":
            if intent not in PROPOSAL_SCHEMAS:
                return ()
            claim, address = STATE_ALLOWED_TOOLS[fsm_state]
            return (address if intent == "CHANGE_ADDRESS" else claim,)
        return STATE_ALLOWED_TOOLS.get(fsm_state, ())

    def export_bound_tool_specs(
        self, fsm_state: FsmState, intent: AfterSalesIntent | None = None
    ) -> tuple[ToolSpec, ...]:
        specs = []
        for name in self.allowed_tool_names(fsm_state, intent):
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
