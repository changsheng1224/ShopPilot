from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import update
from sqlalchemy.orm import Session

from shoppilot.contracts.config import load_policy_config
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.pricing import CheckoutItemInput, PriceQuote
from shoppilot.db.models import Coupon, Product, Sku, User, UserCoupon
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.pricing.checkout import (
    InsufficientStockError,
    calculate_final_price,
    prepare_checkout_draft,
)

NOW = datetime(2026, 1, 15, 12, tzinfo=UTC)
BASKET = (CheckoutItemInput(sku_id="a", qty=1), CheckoutItemInput(sku_id="b", qty=1))


@pytest.fixture
def cart(db_session: Session) -> Session:
    for pid, shop, cat in [("audio", "east", "sound"), ("book", "west", "books")]:
        db_session.add(
            Product(
                product_id=pid, shop_id=shop, name=pid, category=cat, return_policy_tag="returnable"
            )
        )
    for uid in ("user", "other"):
        db_session.add(User(user_id=uid, name=uid, vip_level="regular"))
    db_session.flush()
    for sku, pid, price, stock in [
        ("a", "audio", 18000, 2),
        ("alternate", "audio", 17000, 3),
        ("b", "book", 12000, 2),
    ]:
        db_session.add(
            Sku(
                sku_id=sku,
                product_id=pid,
                specs={"model": sku},
                price_cents=price,
                available_stock=stock,
                frozen_stock=0,
                dispatch_within_hours=24,
            )
        )
    db_session.commit()
    return db_session


def issue(
    session: Session,
    instance: str,
    kind: str,
    *,
    fixed: int | None = None,
    rate: int | None = None,
    minimum: int = 0,
    shop: str | None = None,
    category: str | None = None,
    group: str | None = None,
    owner: str = "user",
    start: datetime = NOW,
    end: datetime = NOW + timedelta(days=5),
    redeemed: bool = False,
) -> None:
    template = "template-" + instance
    session.add(
        Coupon(
            coupon_id=template,
            coupon_type=kind,
            shop_id=shop,
            applicable_category=category,
            discount_cents=fixed,
            pay_rate_bps=rate,
            min_spend_cents=minimum,
            valid_from=start,
            valid_until=end,
            mutex_group=group,
        )
    )
    session.flush()
    session.add(
        UserCoupon(user_coupon_id=instance, coupon_id=template, user_id=owner, is_redeemed=redeemed)
    )
    session.flush()


def quote(session: Session, ids: Sequence[str] | None = None) -> PriceQuote:
    return calculate_final_price(session, user_id="user", items=BASKET, coupon_ids=ids, now=NOW)


def test_global_optimum_uses_both_shops_then_platform_then_vip(cart: Session) -> None:
    cart.execute(update(User).where(User.user_id == "user").values(vip_level="vip"))
    issue(cart, "full", "full_reduction", fixed=5000, minimum=30000)
    issue(cart, "east", "shop", shop="east", fixed=1000, minimum=15000)
    issue(cart, "west", "shop", shop="west", fixed=2000, minimum=10000)
    issue(cart, "platform", "platform", rate=9000, group="sale")
    issue(cart, "worse", "platform", fixed=1800, group="sale")
    before = export_db_snapshot(cart, include_idempotency=True)
    priced = quote(cart)
    assert (
        priced.original_total_cents,
        priced.discount_total_cents,
        priced.final_payable_cents,
    ) == (30000, 11190, 18810)
    assert [
        (line.user_coupon_id, line.layer, line.discount_cents) for line in priced.applied_discounts
    ] == [
        ("full", "full_reduction", 5000),
        ("east", "shop", 1000),
        ("west", "shop", 2000),
        ("platform", "platform", 2200),
        (None, "vip", 990),
    ]
    assert priced == quote(cart, ["platform", "west", "east", "full"])
    assert quote(cart, []).final_payable_cents == 28500
    draft = prepare_checkout_draft(cart, user_id="user", items=tuple(reversed(BASKET)), now=NOW)
    assert draft.quote == priced and draft.requires_user_checkout_confirmation
    assert draft.quote.price_snapshot_at == NOW
    assert export_db_snapshot(cart, include_idempotency=True) == before


def test_auto_can_skip_earlier_discount_to_unlock_larger_shop_coupon(cart: Session) -> None:
    issue(cart, "full", "full_reduction", fixed=5000)
    issue(cart, "larger", "shop", shop="east", minimum=18000, fixed=8000)
    assert quote(cart).selected_coupon_ids == ("larger",)
    with pytest.raises(ShopPilotDomainError) as err:
        quote(cart, ["larger", "full"])
    assert err.value.error_code == ErrorCode.VALIDATION_ERROR


def test_largest_remainder_tie_by_sku_changes_later_category_threshold(cart: Session) -> None:
    cart.execute(update(Sku).where(Sku.sku_id.in_(("a", "b"))).values(price_cents=5))
    issue(cart, "odd", "full_reduction", fixed=1)
    issue(cart, "east", "shop", shop="east", minimum=5, fixed=2)
    issue(cart, "late", "platform", category="books", minimum=5, fixed=3)
    assert quote(cart, ["late", "odd"]).final_payable_cents == 6
    with pytest.raises(ShopPilotDomainError):
        quote(cart, ["odd", "east"])


def test_explicit_coupon_instance_and_scope_errors(cart: Session) -> None:
    issue(cart, "used", "shop", shop="east", fixed=100, redeemed=True)
    cart.add(UserCoupon(user_coupon_id="fresh", user_id="user", coupon_id="template-used"))
    issue(cart, "foreign", "platform", fixed=1000, owner="other")
    issue(cart, "expired", "platform", fixed=10, start=NOW - timedelta(days=1), end=NOW)
    issue(cart, "early", "platform", fixed=10, start=NOW + timedelta(hours=1))
    issue(cart, "wrong-shop", "shop", shop="outside", fixed=1000)
    issue(cart, "wrong-category", "shop", shop="east", category="books", fixed=1000)
    assert quote(cart).selected_coupon_ids == ("fresh",)
    for invalid in (
        "used",
        "template-used",
        "foreign",
        "expired",
        "early",
        "wrong-shop",
        "wrong-category",
    ):
        with pytest.raises(ShopPilotDomainError) as err:
            quote(cart, [invalid])
        assert err.value.error_code == ErrorCode.VALIDATION_ERROR
        assert invalid in str(err.value)


def test_layer_and_global_mutex_limits_and_deterministic_ties(cart: Session) -> None:
    issue(cart, "a-shop", "shop", shop="east", fixed=500, group="shared")
    issue(cart, "b-shop", "shop", shop="west", fixed=500, group="shared")
    issue(cart, "z-shop", "shop", shop="east", fixed=500)
    issue(cart, "one", "platform", fixed=500, group="shared")
    for ids in (["a-shop", "b-shop"], ["a-shop", "one"], ["z-shop", "a-shop"], ["one", "one"]):
        with pytest.raises(ShopPilotDomainError):
            quote(cart, ids)
    assert set(quote(cart).selected_coupon_ids) == {"b-shop", "z-shop"}
    # Same price and one instance instead of two, via a full reduction down to zero.
    issue(cart, "free", "full_reduction", fixed=30000)
    assert quote(cart).selected_coupon_ids == ("free",)


@pytest.mark.parametrize("price,expected", [(5, 2), (7, 4), (9007199254740993, 4503599627370496)])
def test_pay_rate_rounds_payable_with_integer_half_even(
    cart: Session, price: int, expected: int
) -> None:
    cart.execute(update(Sku).where(Sku.sku_id == "a").values(price_cents=price))
    issue(cart, "half", "platform", rate=5000)
    priced = calculate_final_price(cart, user_id="user", items=BASKET[:1], now=NOW)
    assert priced.final_payable_cents == expected
    assert priced.discount_total_cents == price - expected


def test_floor_clawback_and_zero_price(cart: Session) -> None:
    issue(cart, "free", "platform", fixed=50000)
    assert quote(cart).final_payable_cents == 0
    policy = load_policy_config().model_copy(update={"min_payable_cents": 1})
    priced = calculate_final_price(cart, user_id="user", items=BASKET, now=NOW, policy=policy)
    assert (priced.discount_total_cents, priced.final_payable_cents) == (29999, 1)
    assert [(x.layer, x.discount_cents) for x in priced.applied_discounts] == [
        ("platform", 30000),
        ("floor_adjustment", 1),
    ]
    cart.execute(update(Sku).values(price_cents=0))
    assert (
        calculate_final_price(
            cart, user_id="user", items=BASKET, now=NOW, policy=policy
        ).final_payable_cents
        == 0
    )


@pytest.mark.parametrize("stock", [0, 2])
def test_insufficient_aggregate_quantity_returns_reference_and_no_draft(
    cart: Session, stock: int
) -> None:
    issue(cart, "free", "platform", fixed=99999)
    cart.execute(update(Sku).where(Sku.sku_id == "a").values(available_stock=stock))
    items = (*BASKET, CheckoutItemInput(sku_id="a", qty=2))
    before = export_db_snapshot(cart, include_idempotency=True)
    priced = calculate_final_price(cart, user_id="user", items=items, now=NOW)
    assert (
        not priced.in_stock and priced.original_total_cents == priced.final_payable_cents == 66000
    )
    assert priced.discount_total_cents == 0
    assert priced.applied_discounts == ()
    assert priced.selected_coupon_ids == ()
    (short,) = priced.out_of_stock_items
    assert (short.sku_id, short.requested_qty, short.available_stock) == ("a", 3, stock)
    assert [s.sku_id for s in short.alternatives] == ["alternate"]
    with pytest.raises(InsufficientStockError) as err:
        prepare_checkout_draft(cart, user_id="user", items=items, now=NOW)
    assert err.value.error_code == ErrorCode.INSUFFICIENT_STOCK
    assert err.value.out_of_stock_items == priced.out_of_stock_items
    assert export_db_snapshot(cart, include_idempotency=True) == before


@pytest.mark.parametrize("items", [[], [{"sku_id": "a", "qty": 0}], [{"sku_id": "a", "qty": True}]])
def test_invalid_basket(cart: Session, items: object) -> None:
    with pytest.raises(ValidationError):
        calculate_final_price(cart, user_id="user", items=items, now=NOW)  # type: ignore[arg-type]


def test_missing_entities_and_unknown_vip(cart: Session) -> None:
    for user_id, sku in [("missing", "a"), ("user", "missing")]:
        with pytest.raises(ShopPilotDomainError) as err:
            calculate_final_price(
                cart, user_id=user_id, items=[CheckoutItemInput(sku_id=sku, qty=1)], now=NOW
            )
        assert err.value.error_code == ErrorCode.NOT_FOUND
    cart.execute(update(User).where(User.user_id == "user").values(vip_level="new-level"))
    assert quote(cart).final_payable_cents == 30000
