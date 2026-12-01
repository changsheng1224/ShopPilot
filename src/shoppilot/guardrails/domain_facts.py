"""Project trusted tool results into the facts available to one specialist reply."""

from pydantic import TypeAdapter

from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.dto import (
    DisputeTicketDTO,
    OrderDetailDTO,
    OrderSummaryDTO,
    ProductDTO,
    SkuDetailDTO,
)
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.pricing import CheckoutDraft, PriceQuote
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.models import DisputeTicket
from shoppilot.guardrails.tool_guard import ToolGuardContext, operation_for_call
from shoppilot.llm import ToolCallProposal
from shoppilot.services.queries_orders import list_order_after_sales
from shoppilot.tools import ToolContext


def _read_amounts(result: ToolResult, state: ToolGuardContext) -> set[int]:
    raw, name = result.facts, result.tool_name
    if name == "search_products":
        products = TypeAdapter(list[ProductDTO]).validate_python(raw["products"])
        return {sku.price_cents for product in products for sku in product.skus}
    if name == "get_sku_stock_and_price":
        sku = SkuDetailDTO.model_validate(raw)
        return {sku.price_cents, *(alt.price_cents for alt in sku.alternatives)}
    if name == "list_user_orders":
        orders = TypeAdapter(list[OrderSummaryDTO]).validate_python(raw["orders"])
        slot = state.slot
        return {
            order.paid_cents
            for order in orders
            if slot
            and order.user_id == state.actor_user_id
            and slot.order_id in (None, order.order_id)
        }
    if name == "get_order_detail":
        order = OrderDetailDTO.model_validate(raw)
        slot = state.slot
        if (
            order.user_id == state.actor_user_id
            and slot
            and slot.order_id in (None, order.order_id)
        ):
            return {order.paid_cents}
        return set()
    if name == "calculate_final_price":
        quote = PriceQuote.model_validate(raw)
    elif name == "prepare_checkout_draft":
        quote = CheckoutDraft.model_validate(raw).quote
    else:
        return set()
    if quote.user_id != state.actor_user_id:
        return set()
    amounts = {v for line in quote.items for v in (line.unit_price_cents, line.subtotal_cents)}
    amounts.add(quote.original_total_cents)
    if quote.in_stock:
        amounts.update((quote.discount_total_cents, quote.final_payable_cents))
        for discount in quote.applied_discounts:
            amounts.add(discount.discount_cents)
            if discount.coupon_id and discount.min_spend_cents is not None:
                amounts.add(discount.min_spend_cents)
    return amounts


def domain_output_facts(
    context: ToolContext, state: ToolGuardContext, call: ToolCallProposal, result: ToolResult
) -> OutputFactContext:
    """Consume the result of the server dispatcher, never a model's structured facts."""
    empty = OutputFactContext(fsm_state=state.fsm_state, strict_mode=state.injection_risk != "none")
    if (
        not result.ok
        or result.error_code is not None
        or result.tool_name != call.name
        or call.name not in state.allowed_tools
        or state.slot is None
        or not state.actor_user_id
        or context.actor_user_id != state.actor_user_id
    ):
        return empty
    if result.risk_level == "read":
        return empty.model_copy(
            update={"extra_allowed_amounts_cents": tuple(sorted(_read_amounts(result, state)))}
        )
    op = operation_for_call(call, state)
    receipt = MutationResult.model_validate(result.facts, strict=True)
    if op is None or receipt.idempotency_key != op.key or not receipt.ok or receipt.error_code:
        return empty
    stored = op.stored_receipt(context)
    if stored is None or stored != receipt.model_copy(update={"replayed": True}):
        return empty
    if call.name in ("update_shipping_address", "create_after_sales_request"):
        card = state.confirmation_snapshot
        if card is None or card.order_id != state.slot.order_id:
            return empty
        case = None
        if call.name == "update_shipping_address":
            if receipt.entity_type != "order" or receipt.entity_id != card.order_id:
                return empty
        else:
            cases = list_order_after_sales(context.session, card.order_id) or ()
            case = next((c for c in cases if c.after_sales_id == receipt.entity_id), None)
            if case is None or receipt.entity_type != "after_sales":
                return empty
        return OutputFactContext(
            fsm_state=state.fsm_state,
            intent=card.intent,
            strict_mode=empty.strict_mode,
            confirmation_snapshot=card,
            refund_quote=state.refund_quote,
            mutation_receipt=receipt,
            after_sales=case,
        )
    confirmed_cancel = None
    ticket = None
    if call.name == "cancel_order":
        if receipt.entity_type != "order" or receipt.entity_id != state.slot.order_id:
            return empty
        confirmed_cancel = state.slot.order_id
    else:
        row = context.session.get(DisputeTicket, receipt.entity_id)
        registration = state.registration
        if (
            receipt.entity_type != "dispute_ticket"
            or row is None
            or registration is None
            or (row.order_id, row.user_id, row.category)
            != (state.slot.order_id, state.actor_user_id, registration.category)
        ):
            return empty
        ticket = DisputeTicketDTO.model_validate(row)
    return OutputFactContext(
        fsm_state=state.fsm_state,
        strict_mode=empty.strict_mode,
        mutation_receipt=receipt,
        confirmed_cancel_order_id=confirmed_cancel,
        confirmed_ticket=ticket,
    )
