"""Merchandise refund limits based on the original sale and subsequent after-sales cases."""

from collections import Counter
from collections.abc import Sequence

from sqlalchemy.orm import Session

from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.dto import ACTIVE_AFTER_SALES_STATUSES, AppliedPromotionDTO, OrderDetailDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import PolicyRuleId, RefundBreakdownLine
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


def exited_lines(order: OrderDetailDTO) -> set[str]:
    exited = {case.item_id for case in order.after_sales if case.settled and case.removes_line}
    # Several historical payouts can prove a line exhausted even when no single
    # application can be identified as the one that consumed its final cent.
    legacy = {
        case.item_id
        for case in order.after_sales
        if case.settled and case.after_sales_type == "REFUND_ONLY" and case.full_line_refund is None
    }
    if legacy:
        clawback = any(p.promotion_type == "full_reduction" for p in order.applied_promotions)
        for line in order.items:
            cap = line.unit_price_cents * line.qty if clawback else line.paid_cents
            if line.item_id in legacy and cap > 0 and line.refunded_cents >= cap:
                exited.add(line.item_id)
    return exited


def unresolved_cash_lines(order: OrderDetailDTO) -> set[str]:
    return {
        case.item_id
        for case in order.after_sales
        if case.settled and case.after_sales_type == "REFUND_ONLY" and case.full_line_refund is None
    } - exited_lines(order)


def remaining_freight(order: OrderDetailDTO, selected: set[str], quality: bool) -> int:
    if not quality and (order.status != "PAID" or order.shipped_at is not None):
        return 0
    returned = exited_lines(order)
    active = [case for case in order.after_sales if case.status in ACTIVE_AFTER_SALES_STATUSES]
    current = selected - returned - {case.item_id for case in active}
    if (
        not current
        or unresolved_cash_lines(order)
        or not {item.item_id for item in order.items} <= returned | current
    ):
        return 0
    used = sum(c.shipping_refund_cents for c in order.after_sales if c.settled)
    return max(0, order.shipping_cents - used - sum(c.shipping_refund_cents for c in active))


def freight_only_order(order: OrderDetailDTO) -> bool:
    return order.shipping_cents > 0 and order.paid_cents == order.shipping_cents


def can_exit_before_freight(order: OrderDetailDTO, item_id: str, quality: bool) -> bool:
    if not freight_only_order(order) or not (
        quality or (order.status == "PAID" and order.shipped_at is None)
    ):
        return False
    later_lines = {line.item_id for line in order.items} - exited_lines(order) - {item_id}
    return bool(later_lines)


def order_goods_exposure(order: OrderDetailDTO) -> int:
    return sum(item.refunded_cents for item in order.items) + sum(
        c.refund_cents for c in order.after_sales if c.status in ACTIVE_AFTER_SALES_STATUSES
    )


def address_refund_rule(order: OrderDetailDTO) -> PolicyRuleId | None:
    if any(case.status in ACTIVE_AFTER_SALES_STATUSES for case in order.after_sales):
        return "ORDER_AFTER_SALES_ACTIVE"
    remaining = {item.item_id for item in order.items} - exited_lines(order)
    if order.items and not remaining:
        return "ALL_ITEMS_RETURNED"
    if remaining and remaining <= unresolved_cash_lines(order):
        return "REFUND_HISTORY_REVIEW"
    return None


def _refund_history(order: OrderDetailDTO) -> tuple[Counter[str], set[str]]:
    reserved: Counter[str] = Counter()
    for case in order.after_sales:
        active = case.status in ACTIVE_AFTER_SALES_STATUSES
        if active:
            reserved[case.item_id] += case.refund_cents
    return reserved, exited_lines(order)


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
    for k in sorted(reserved.keys() - affected):
        breakdown.append(
            RefundBreakdownLine(
                kind="in_flight_reserved",
                label="Other order line",
                item_id=k,
                amount_cents=reserved[k],
            )
        )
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


def pending_exit_changes_quote(
    session: Session,
    order: OrderDetailDTO,
    item_id: str,
    policy: PolicyConfig,
    quality: bool,
    goods: int,
    freight: int,
) -> bool:
    # Compare the locked quote with the result if outstanding whole-line exits settle.
    # Moving a reservation into the settled balance must preserve total cash exposure.
    pending = [
        c
        for c in order.after_sales
        if c.status in ACTIVE_AFTER_SALES_STATUSES and c.removes_line and c.item_id != item_id
    ]
    if not pending:
        return False
    settled: Counter[str] = Counter()
    ids = {c.after_sales_id for c in pending}
    for c in pending:
        settled[c.item_id] += c.refund_cents
    projected = order.model_copy(
        update={
            "after_sales": tuple(
                c.model_copy(update={"status": "REFUNDED"}) if c.after_sales_id in ids else c
                for c in order.after_sales
            ),
            "items": tuple(
                line.model_copy(
                    update={"refunded_cents": line.refunded_cents + settled[line.item_id]}
                )
                for line in order.items
            ),
        }
    )
    return (
        single_item_refundable_cents(session, projected, item_id, policy) != goods
        or remaining_freight(projected, {item_id}, quality) != freight
    )


def single_item_refundable_cents(
    session: Session, order: OrderDetailDTO, item_id: str, policy: PolicyConfig
) -> int:
    amount, _ = merchandise_refund(session, order, (item_id,), policy)
    return amount
