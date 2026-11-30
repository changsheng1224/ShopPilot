"""Eligible coupon instances and legal layer combinations for a shopping basket."""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime

from shoppilot.contracts.dto import UserCouponDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.pricing import PriceLineItem


@dataclass(frozen=True)
class ScopedCoupon:
    coupon: UserCouponDTO
    sku_ids: tuple[str, ...]


def _scope(
    coupon: UserCouponDTO, items: Sequence[PriceLineItem], now: datetime
) -> ScopedCoupon | str:
    """Return the eligible SKU set or the reason this instance cannot be used."""
    if coupon.is_redeemed:
        return "Coupon already redeemed."
    if not coupon.valid_from <= now < coupon.valid_until:
        return "Coupon outside its validity period."
    shop_items = [
        line for line in items if coupon.shop_id is None or line.shop_id == coupon.shop_id
    ]
    if not shop_items:
        return "Shop not represented in the basket."
    scoped = [
        line
        for line in shop_items
        if coupon.applicable_category is None or line.category == coupon.applicable_category
    ]
    if not scoped:
        return "Category not represented in the eligible shop subtotal."
    if sum(line.subtotal_cents for line in scoped) < coupon.min_spend_cents:
        return "Minimum spend not reached."
    return ScopedCoupon(coupon, tuple(line.sku_id for line in scoped))


def _slot(choice: ScopedCoupon) -> tuple[int, str]:
    coupon = choice.coupon
    if coupon.coupon_type == "shop":
        return 1, coupon.shop_id or ""
    return (0, "") if coupon.coupon_type == "full_reduction" else (2, "")


def _compatible(choices: tuple[ScopedCoupon, ...]) -> bool:
    groups = [c.coupon.mutex_group for c in choices if c.coupon.mutex_group is not None]
    return len(groups) == len(set(groups))


def _legal_combinations(
    slots: Sequence[list[ScopedCoupon]], start: int, selected: tuple[ScopedCoupon, ...]
) -> Iterator[tuple[ScopedCoupon, ...]]:
    yield selected
    for index in range(start, len(slots)):
        for choice in slots[index]:
            combined = (*selected, choice)
            if _compatible(combined):
                yield from _legal_combinations(slots, index + 1, combined)


def coupon_combinations(
    owned: tuple[UserCouponDTO, ...],
    ids: Sequence[str] | None,
    items: tuple[PriceLineItem, ...],
    now: datetime,
) -> Iterator[tuple[ScopedCoupon, ...]]:
    if ids is not None:
        if len(set(ids)) != len(ids):
            raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Duplicate coupon instance.")
        by_id = {coupon.user_coupon_id: coupon for coupon in owned}
        selected = []
        for instance in ids:
            if instance not in by_id:
                raise ShopPilotDomainError(
                    ErrorCode.VALIDATION_ERROR, f"Coupon not held: {instance}"
                )
            scoped = _scope(by_id[instance], items, now)
            if isinstance(scoped, str):
                raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, f"{instance}: {scoped}")
            selected.append(scoped)
        choices = tuple(sorted(selected, key=_slot))
        if len({_slot(c) for c in choices}) != len(choices):
            raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Too many coupons in one layer.")
        if not _compatible(choices):
            raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Conflicting coupon groups.")
        yield choices
        return

    slots: dict[tuple[int, str], list[ScopedCoupon]] = defaultdict(list)
    for coupon in owned:
        scoped = _scope(coupon, items, now)
        if isinstance(scoped, ScopedCoupon):
            slots[_slot(scoped)].append(scoped)
    yield from _legal_combinations([slots[key] for key in sorted(slots)], 0, ())
