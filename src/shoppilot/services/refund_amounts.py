"""Merchandise refund limits based on the original sale and subsequent after-sales cases."""

from collections import Counter
from collections.abc import Sequence

from sqlalchemy.orm import Session

from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.dto import ACTIVE_AFTER_SALES_STATUSES, AppliedPromotionDTO, OrderDetailDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import RefundBreakdownLine
from shoppilot.services.queries_catalog import get_sku_detail


def _lost_discount_shares(
    session: Session, order: OrderDetailDTO, promo: AppliedPromotionDTO, removed: set[str]
) -> dict[str, int]:
    """Original discount allocation when the remaining basket loses the promotion."""
    if promo.shop_id is not None and promo.shop_id != order.shop_id:
        return {}
    gross: dict[str, int] = {}
    for line in order.items:
        if promo.applicable_category is not None:
            sku = get_sku_detail(session, line.sku_id)
            if sku is None:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Order SKU not found.")
            if sku.category != promo.applicable_category:
                continue
        gross[line.item_id] = line.unit_price_cents * line.qty
    retained = gross.keys() - removed
    total = sum(gross.values())
    if total == 0 or sum(gross[k] for k in retained) >= promo.min_spend_cents:
        return {}
    net = total - promo.discount_cents
    shares = {key: divmod(amount * net, total) for key, amount in gross.items()}
    by_remainder = sorted(shares, key=lambda key: (-shares[key][1], key))
    extra = set(by_remainder[: net - sum(base for base, _ in shares.values())])
    return {k: gross[k] - base - (k in extra) for k, (base, _) in shares.items()}


def _refund_history(order: OrderDetailDTO) -> tuple[Counter[str], set[str]]:
    reserved: Counter[str] = Counter()
    returned = set()
    for case in order.after_sales:
        active = case.status in ACTIVE_AFTER_SALES_STATUSES
        if active:
            reserved[case.item_id] += case.refund_cents
        if case.after_sales_type == "RETURN_REFUND" and (
            active or case.status == "REFUNDED" or case.refund_id is not None
        ):
            returned.add(case.item_id)
    return reserved, returned


def merchandise_refund(
    session: Session, order: OrderDetailDTO, item_ids: Sequence[str], policy: PolicyConfig
) -> tuple[int, tuple[RefundBreakdownLine, ...]]:
    items = {line.item_id: line for line in order.items}
    selected = set(item_ids)
    if isinstance(item_ids, str) or not selected or len(selected) != len(item_ids):
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Expected distinct order item IDs.")
    if not selected <= items.keys():
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Item not found on this order.")
    reserved, returned = _refund_history(order)
    selected -= returned
    if not selected:
        return 0, ()

    removed = selected | returned
    breakdown: list[RefundBreakdownLine] = []
    affected = set(selected)
    released: Counter[str] = Counter()
    clawback = 0
    for promo in order.applied_promotions:
        if not policy.clawback_broken_full_reduction or promo.promotion_type != "full_reduction":
            continue
        shares = _lost_discount_shares(session, order, promo, removed)
        if not shares.keys() & selected:
            continue
        affected.update(shares.keys() & returned)
        released.update(shares)
        lost = sum(shares[k] for k in shares.keys() - removed)
        if lost:
            clawback += lost
            breakdown.append(
                RefundBreakdownLine(
                    kind="promotion_clawback", label=promo.promotion_id, amount_cents=lost
                )
            )

    available = -clawback
    for k in sorted(affected):
        item = items[k]
        breakdown.append(
            RefundBreakdownLine(
                kind="item_base",
                label="Allocated goods payment",
                item_id=k,
                amount_cents=item.paid_cents,
            )
        )
        if item.refunded_cents:
            breakdown.append(
                RefundBreakdownLine(
                    kind="already_refunded",
                    label="Settled",
                    item_id=k,
                    amount_cents=item.refunded_cents,
                )
            )
        if reserved[k]:
            breakdown.append(
                RefundBreakdownLine(
                    kind="in_flight_reserved", label="Reserved", item_id=k, amount_cents=reserved[k]
                )
            )
        available += item.paid_cents - item.refunded_cents - reserved[k]
    # Only lost full-reduction discounts can be returned above the original allocation.
    line_limit = sum(
        max(
            0,
            min(items[k].unit_price_cents * items[k].qty, items[k].paid_cents + released[k])
            - items[k].refunded_cents
            - reserved[k],
        )
        for k in selected
    )
    order_limit = (
        order.paid_cents
        - order.shipping_cents
        - reserved.total()
        - sum(line.refunded_cents for line in order.items)
    )
    amount = max(0, min(available, line_limit, order_limit))
    if available > amount:
        breakdown.append(
            RefundBreakdownLine(
                kind="balance_limit",
                label="Remaining refund limit",
                amount_cents=available - amount,
            )
        )
    return amount, tuple(breakdown)


def single_item_refundable_cents(
    session: Session, order: OrderDetailDTO, item_id: str, policy: PolicyConfig
) -> int:
    amount, _ = merchandise_refund(session, order, (item_id,), policy)
    return amount
