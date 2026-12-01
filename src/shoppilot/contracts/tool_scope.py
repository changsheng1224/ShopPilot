"""Tool permissions shared by the single after-sales graph and specialist dispatch."""

from types import MappingProxyType

from shoppilot.contracts.confirmation import PROPOSAL_SCHEMAS
from shoppilot.contracts.fsm import AfterSalesIntent, FsmState
from shoppilot.contracts.multi_agent import AgentDomain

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


def state_tool_names(
    fsm_state: FsmState, intent: AfterSalesIntent | None = None
) -> tuple[str, ...]:
    if fsm_state == "EXECUTE_MUTATION":
        if intent not in PROPOSAL_SCHEMAS:
            return ()
        claim, address = STATE_ALLOWED_TOOLS[fsm_state]
        return (address if intent == "CHANGE_ADDRESS" else claim,)
    return STATE_ALLOWED_TOOLS.get(fsm_state, ())


DOMAIN_ALLOWED_TOOLS: MappingProxyType[AgentDomain, frozenset[str]] = MappingProxyType(
    {
        "sales": frozenset(
            {
                "search_products",
                "get_sku_stock_and_price",
                "calculate_final_price",
                "prepare_checkout_draft",
            }
        ),
        "order": frozenset(
            {
                "list_user_orders",
                "get_order_detail",
                "get_shipment_tracking",
                "check_after_sales_eligibility",
                "update_shipping_address",
                "cancel_order",
                "register_expedite_shipment",
            }
        ),
        "dispute": frozenset(
            {
                "list_user_orders",
                "get_order_detail",
                "get_shipment_tracking",
                "check_after_sales_eligibility",
                "escalate_to_human_ticket",
            }
        ),
        "after_sales": frozenset(name for names in STATE_ALLOWED_TOOLS.values() for name in names),
    }
)


def domain_tool_names(
    domain: AgentDomain, state: FsmState, intent: AfterSalesIntent | None
) -> frozenset[str]:
    if domain == "after_sales":
        return frozenset(state_tool_names(state, intent))
    return DOMAIN_ALLOWED_TOOLS[domain]
