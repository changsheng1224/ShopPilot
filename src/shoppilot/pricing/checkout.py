"""Deterministic shopping basket quotes; no reservation or payment is performed."""

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

from pydantic import ConfigDict, Field, validate_call
from sqlalchemy.orm import Session

from shoppilot.contracts.common import Identifier
from shoppilot.contracts.config import PolicyConfig, load_policy_config
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.pricing import (
    AppliedDiscountLine,
    CheckoutDraft,
    CheckoutItemInput,
    OutOfStockItem,
    PriceLineItem,
    PriceQuote,
)
from shoppilot.pricing.coupons import ScopedCoupon, coupon_combinations
from shoppilot.services.queries_catalog import get_sku_detail, list_user_coupons
from shoppilot.services.queries_orders import get_user


class InsufficientStockError(ShopPilotDomainError):
    def __init__(self, out_of_stock_items: tuple[OutOfStockItem, ...]) -> None:
        super().__init__(ErrorCode.INSUFFICIENT_STOCK, "Basket contains insufficient stock.")
        self.out_of_stock_items = out_of_stock_items


def _basket(
    session: Session,
    items: Sequence[CheckoutItemInput],
) -> tuple[tuple[PriceLineItem, ...], tuple[OutOfStockItem, ...]]:
    quantities: Counter[str] = Counter()
    for item in items:
        quantities[item.sku_id] += item.qty
    lines = []
    shortages = []
    for sku_id, qty in sorted(quantities.items()):
        sku = get_sku_detail(session, sku_id)
        if sku is None:
            raise ShopPilotDomainError(ErrorCode.NOT_FOUND, f"SKU not found: {sku_id}")
        lines.append(
            PriceLineItem(
                sku_id=sku_id,
                product_id=sku.product_id,
                shop_id=sku.shop_id,
                product_name=sku.product_name,
                category=sku.category,
                qty=qty,
                unit_price_cents=sku.price_cents,
                subtotal_cents=sku.price_cents * qty,
            )
        )
        if qty > sku.available_stock:
            shortages.append(
                OutOfStockItem(
                    sku_id=sku_id,
                    product_id=sku.product_id,
                    requested_qty=qty,
                    available_stock=sku.available_stock,
                    alternatives=sku.alternatives,
                )
            )
    return tuple(lines), tuple(shortages)


def _pay_at_rate(cents: int, rate_bps: int) -> int:
    payable, remainder = divmod(cents * rate_bps, 10_000)
    if remainder > 5000 or (remainder == 5000 and payable % 2):
        payable += 1
    return payable


def _allocate_discount(
    balances: dict[str, int], ids: tuple[str, ...], discount: int, subtotal: int
) -> None:
    if discount == 0:
        return
    shares = {key: divmod(discount * balances[key], subtotal) for key in ids}
    extra = discount - sum(share for share, _ in shares.values())
    for key, (share, _) in shares.items():
        balances[key] -= share
    for key in sorted(ids, key=lambda key: (-shares[key][1], key))[:extra]:
        balances[key] -= 1


def _apply_combination(
    base: dict[str, int],
    choices: tuple[ScopedCoupon, ...],
    vip_rate: int,
    floor: int,
    *,
    explicit: bool,
) -> tuple[int, tuple[AppliedDiscountLine, ...]] | None:
    balances = base.copy()
    discounts = []
    for choice in choices:
        coupon = choice.coupon
        subtotal = sum(balances[key] for key in choice.sku_ids)
        if subtotal < coupon.min_spend_cents:
            if explicit:
                raise ShopPilotDomainError(
                    ErrorCode.VALIDATION_ERROR,
                    f"{coupon.user_coupon_id}: minimum spend not reached after discounts.",
                )
            return None
        if coupon.discount_cents is not None:
            amount = min(subtotal, coupon.discount_cents)
        else:
            assert coupon.pay_rate_bps is not None  # Enforced by the stored coupon contract.
            amount = subtotal - _pay_at_rate(subtotal, coupon.pay_rate_bps)
        _allocate_discount(balances, choice.sku_ids, amount, subtotal)
        discounts.append(
            AppliedDiscountLine(
                layer=coupon.coupon_type,
                label=coupon.coupon_id,
                coupon_id=coupon.coupon_id,
                user_coupon_id=coupon.user_coupon_id,
                min_spend_cents=coupon.min_spend_cents,
                discount_cents=amount,
            )
        )
    remaining = sum(balances.values())
    payable = _pay_at_rate(remaining, vip_rate)
    if payable < remaining:
        discounts.append(
            AppliedDiscountLine(layer="vip", label="会员折扣", discount_cents=remaining - payable)
        )
    if payable < floor:
        discounts.append(
            AppliedDiscountLine(
                layer="floor_adjustment",
                label="最低应付收回优惠",
                discount_cents=floor - payable,
            )
        )
        payable = floor
    return payable, tuple(discounts)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def calculate_final_price(
    session: Session,
    *,
    user_id: Identifier,
    items: Annotated[Sequence[CheckoutItemInput], Field(min_length=1)],
    coupon_ids: Sequence[Identifier] | None = None,
    now: datetime | None = None,
    policy: PolicyConfig | None = None,
) -> PriceQuote:
    instant = now if now is not None else datetime.now(UTC)
    instant = instant.replace(tzinfo=UTC) if instant.tzinfo is None else instant.astimezone(UTC)
    user = get_user(session, user_id)
    if user is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "User not found.")
    lines, shortages = _basket(session, items)
    base = {line.sku_id: line.subtotal_cents for line in lines}
    original = sum(base.values())
    payable = original
    discounts: tuple[AppliedDiscountLine, ...] = ()
    selected: tuple[str, ...] = ()
    if not shortages:
        config = policy or load_policy_config()
        rate = config.vip_pay_rate_bps.get(user.vip_level, 10000)
        owned = list_user_coupons(session, user_id, only_available=False)
        if owned is None:
            raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "User not found.")
        best: tuple[int, int, tuple[str, ...]] | None = None
        for choices in coupon_combinations(owned, coupon_ids, lines, instant):
            result = _apply_combination(
                base,
                choices,
                rate,
                min(original, config.min_payable_cents),
                explicit=coupon_ids is not None,
            )
            if result is None:
                continue
            price, detail = result
            ids = tuple(sorted(c.coupon.user_coupon_id for c in choices))
            rank = (price, len(ids), ids)
            if best is None or rank < best:
                best, payable, discounts, selected = rank, price, detail, ids
    return PriceQuote(
        user_id=user_id,
        in_stock=not shortages,
        items=lines,
        out_of_stock_items=shortages,
        original_total_cents=original,
        discount_total_cents=original - payable,
        final_payable_cents=payable,
        applied_discounts=discounts,
        selected_coupon_ids=selected,
        price_snapshot_at=instant,
    )


def prepare_checkout_draft(
    session: Session,
    *,
    user_id: str,
    items: Sequence[CheckoutItemInput],
    coupon_ids: Sequence[str] | None = None,
    now: datetime | None = None,
    policy: PolicyConfig | None = None,
) -> CheckoutDraft:
    quote = calculate_final_price(
        session, user_id=user_id, items=items, coupon_ids=coupon_ids, now=now, policy=policy
    )
    if not quote.in_stock:
        raise InsufficientStockError(quote.out_of_stock_items)
    return CheckoutDraft(
        draft_id=uuid4().hex, quote=quote, notice="价格与库存以结算时为准，请在结算页确认下单。"
    )
