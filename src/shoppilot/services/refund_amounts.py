"""Read-only merchandise refund limits using order prices and settled business facts."""

from sqlalchemy.orm import Session

from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.dto import ACTIVE_AFTER_SALES_STATUSES, AppliedPromotionDTO, OrderDetailDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.services.queries_catalog import get_sku_detail


def _retained_discount(
    session: Session, order: OrderDetailDTO, promo: AppliedPromotionDTO, removed: set[str]
) -> int:
    """Discount to add back to retained lines when this promotion loses its threshold."""
    if promo.shop_id is not None and promo.shop_id != order.shop_id:
        return 0
    gross = {}
    for line in order.items:
        if promo.applicable_category is not None:
            sku = get_sku_detail(session, line.sku_id)
            if sku is None:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Order SKU not found.")
            if sku.category != promo.applicable_category:
                continue
        gross[line.item_id] = line.unit_price_cents * line.qty
    retained = gross.keys() - removed
    retained_gross = sum(gross[key] for key in retained)
    total = sum(gross.values())
    if not retained_gross or retained_gross >= promo.min_spend_cents:
        return 0
    # Allocate the post-promotion subtotal using the same largest-remainder convention
    # as order-item paid amounts, including the item-id tie break.
    net = total - promo.discount_cents
    shares = {key: divmod(amount * net, total) for key, amount in gross.items()}
    by_remainder = sorted(shares, key=lambda key: (-shares[key][1], key))
    extra = set(by_remainder[: net - sum(base for base, _ in shares.values())])
    return retained_gross - sum(shares[key][0] + (key in extra) for key in retained)


def single_item_refundable_cents(
    session: Session, order: OrderDetailDTO, item_id: str, policy: PolicyConfig
) -> int:
    items = {line.item_id: line for line in order.items}
    if item_id not in items:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Item not found on this order.")
    used = {key: line.refunded_cents for key, line in items.items()}
    returned = set()
    for case in order.after_sales:
        active = case.status in ACTIVE_AFTER_SALES_STATUSES
        if active:
            used[case.item_id] += case.refund_cents
        if case.after_sales_type == "RETURN_REFUND" and (
            active or case.status == "REFUNDED" or case.refund_id is not None
        ):
            returned.add(case.item_id)
    if item_id in returned:
        return 0
    item = items[item_id]
    goods_paid = order.paid_cents - order.shipping_cents
    order_balance = goods_paid - sum(used.values())
    available = item.paid_cents - used[item_id]
    promotions = [p for p in order.applied_promotions if p.promotion_type == "full_reduction"]
    if policy.clawback_broken_full_reduction and promotions:
        removed = returned | {item_id}
        retained_paid = sum(line.paid_cents for key, line in items.items() if key not in removed)
        clawback = sum(_retained_discount(session, order, p, removed) for p in promotions)
        available = goods_paid - retained_paid - clawback - sum(used[key] for key in removed)
    line_balance = item.unit_price_cents * item.qty - used[item_id]
    return max(0, min(available, line_balance, order_balance))
