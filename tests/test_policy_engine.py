from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import delete, update
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.config import PolicyConfig, load_policy_config
from shoppilot.contracts.policy import EligibilityResult, ReasonCode
from shoppilot.db.models import AfterSales, Order, OrderItem, Product, Shipment, Sku
from shoppilot.db.seeder import demo_seed_path, reset_and_load_seed
from shoppilot.policies.engine import (
    check_address_change_eligibility,
    check_exchange_eligibility,
    check_return_eligibility,
)
from shoppilot.services.mutations import advance_after_sales_status, create_after_sales_request
from shoppilot.services.queries_orders import get_order_detail
from shoppilot.services.refund_amounts import single_item_refundable_cents

NOW = datetime(2026, 1, 15, 12, tzinfo=UTC)
ORDER = "recent-delivery"
ITEM = "recent-headset"


@pytest.fixture
def shop(db_session: Session) -> Session:
    reset_and_load_seed(db_session, demo_seed_path(), Settings(env="test"))
    return db_session


def cash(
    session: Session,
    *,
    order: str = ORDER,
    item: str = ITEM,
    reason: ReasonCode = "NO_REASON",
    now: datetime = NOW,
    amount: int | None = None,
    only: bool = False,
    policy: PolicyConfig | None = None,
) -> EligibilityResult:
    return check_return_eligibility(
        session,
        order_id=order,
        item_id=item,
        after_sales_type="REFUND_ONLY" if only else "RETURN_REFUND",
        reason_code=reason,
        now=now,
        requested_refund_cents=amount,
        policy=policy,
    )


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("return_window_days", -1),
        ("quality_warranty_days", 6),
        ("quote_ttl_minutes", 0),
        ("auto_refund_max_cents", True),
        ("min_payable_cents", -1),
        ("vip_pay_rate_bps", {"vip": 10001}),
        ("clawback_broken_full_reduction", "false"),
    ],
)
def test_invalid_policy_rejected(field: str, bad: object) -> None:
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({**load_policy_config().model_dump(), field: bad})


@pytest.mark.parametrize(
    ("age", "reason", "decision"),
    [
        (timedelta(days=6, hours=23), "NO_REASON", "allow"),
        (timedelta(days=7), "NO_REASON", "allow"),
        (timedelta(days=7, minutes=1), "NO_REASON", "deny"),
        (timedelta(days=15), "QUALITY_DEFECT", "require_human"),
        (timedelta(days=15, milliseconds=1), "QUALITY_DEFECT", "deny"),
    ],
)
def test_delivery_boundaries(
    shop: Session, age: timedelta, reason: ReasonCode, decision: str
) -> None:
    result = cash(shop, now=NOW - timedelta(days=3) + age, reason=reason)
    assert (result.decision, result.eligible) == (decision, decision == "allow")
    assert result.facts["elapsed_seconds"] == age.total_seconds()


@pytest.mark.parametrize("state", ["DELIVERED", "COMPLETED"])
def test_missing_delivery_timestamp_precedes_reason(shop: Session, state: str) -> None:
    shop.execute(
        update(Order).where(Order.order_id == ORDER).values(status=state, delivered_at=None)
    )
    decision = cash(shop, only=True)
    assert (decision.decision, decision.policy_rule_id) == (
        "require_human",
        "MISSING_DELIVERY_TIMESTAMP",
    )


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("NO_REASON", "deny"),
        ("WRONG_ITEM", "allow"),
        ("DAMAGED", "allow"),
        ("QUALITY_DEFECT", "allow"),
        ("OTHER", "require_human"),
    ],
)
def test_delivered_cash_only(shop: Session, reason: ReasonCode, expected: str) -> None:
    assert cash(shop, reason=reason, only=True).decision == expected


@pytest.mark.parametrize(
    "anomaly,expected",
    [
        ("lost", "require_human"),
        ("delayed", "require_human"),
        ("damaged", "require_human"),
        ("none", "deny"),
        (None, "require_human"),
    ],
)
def test_in_transit_cash_only(shop: Session, anomaly: str | None, expected: str) -> None:
    oid = "delayed-parcel"
    if anomaly is None:
        shop.execute(delete(Shipment).where(Shipment.order_id == oid))
    else:
        shop.execute(update(Shipment).where(Shipment.order_id == oid).values(anomaly=anomaly))
    assert cash(shop, order=oid, item="delayed-headset", only=True).decision == expected
    assert cash(shop, order=oid, item="delayed-headset").decision == "deny"


def test_order_and_item_ownership_and_open_state(shop: Session) -> None:
    assert cash(shop, order="missing").decision == cash(shop, item="older-pouch").decision == "deny"
    assert cash(shop, order="awaiting-dispatch", item="paid-headset", only=True).decision == "allow"
    assert cash(shop, order="awaiting-dispatch", item="paid-headset").decision == "deny"
    for state in ("CREATED", "CANCELLED"):
        shop.execute(update(Order).where(Order.order_id == ORDER).values(status=state))
        assert cash(shop, only=True).decision == "deny"


@pytest.mark.parametrize("tag,category", [("non_returnable", "audio"), ("returnable", "digital")])
def test_product_restrictions_and_quality_exception(shop: Session, tag: str, category: str) -> None:
    shop.execute(
        update(Product)
        .where(Product.product_id == "headset")
        .values(
            return_policy_tag=tag,
            category=category,
        )
    )
    assert cash(shop).decision == "deny"
    assert cash(shop, reason="QUALITY_DEFECT").decision == "allow"


def test_red_line_and_injected_policy(shop: Session) -> None:
    shop.execute(update(Order).where(Order.order_id == ORDER).values(paid_cents=25000))
    shop.execute(
        update(OrderItem)
        .where(OrderItem.item_id == ITEM)
        .values(paid_cents=25000, unit_price_cents=25000)
    )
    assert cash(shop, amount=20000).decision == "allow"
    high = cash(shop, amount=20001)
    assert (high.decision, high.facts["refund_cents"]) == ("require_human", 20001)
    custom = load_policy_config().model_copy(update={"auto_refund_max_cents": 25000})
    assert cash(shop).decision == "require_human"
    assert cash(shop, policy=custom).decision == "allow"


def test_active_case_locks_item_and_order_address(shop: Session) -> None:
    oid = "awaiting-dispatch"
    assert check_address_change_eligibility(shop, order_id=oid).decision == "allow"
    assert check_address_change_eligibility(shop, order_id=ORDER).decision == "deny"
    shop.add(
        AfterSales(
            after_sales_id="active",
            order_id=oid,
            item_id="paid-pouches",
            after_sales_type="RETURN_REFUND",
            refund_cents=100,
            status="APPROVED",
        )
    )
    shop.flush()
    assert check_address_change_eligibility(shop, order_id=oid).decision == "deny"
    assert cash(shop, order=oid, item="paid-pouches", only=True).decision == "deny"
    assert cash(shop, order=oid, item="paid-headset", only=True).decision == "allow"
    shop.execute(
        update(AfterSales).where(AfterSales.after_sales_id == "active").values(status="CLOSED")
    )
    assert check_address_change_eligibility(shop, order_id=oid).decision == "allow"
    shop.execute(update(Order).where(Order.order_id == oid).values(shipped_at=NOW))
    assert check_address_change_eligibility(shop, order_id=oid).decision == "deny"


def test_exchange_uses_order_price_live_stock_and_same_product(shop: Session) -> None:
    def exchange(target: str) -> EligibilityResult:
        return check_exchange_eligibility(
            shop,
            order_id=ORDER,
            item_id=ITEM,
            target_sku_id=target,
            reason_code="QUALITY_DEFECT",
            now=NOW,
        )

    assert exchange("white").decision == "allow"
    assert exchange("missing").decision == exchange("pouch").decision == "deny"
    unavailable = exchange("black")
    assert (unavailable.decision, unavailable.facts["alternative_sku_ids"]) == ("deny", ["white"])
    shop.execute(update(Sku).where(Sku.sku_id == "white").values(price_cents=10100))
    assert exchange("white").decision == "require_human"
    shop.execute(update(Sku).where(Sku.sku_id == "black").values(available_stock=1))
    assert exchange("black").decision == "allow"


def test_quote_after_prior_clawback_drives_implicit_red_line(shop: Session) -> None:
    # Both lines originally cost 23000. The first physical return broke the 8000 discount.
    oid = "awaiting-dispatch"
    shop.execute(
        update(Order)
        .where(Order.order_id == oid)
        .values(
            paid_cents=38600,
            shipping_cents=600,
            status="DELIVERED",
            delivered_at=NOW,
            applied_promotions=[
                {
                    "promotion_id": "bundle",
                    "promotion_type": "full_reduction",
                    "discount_cents": 8000,
                    "min_spend_cents": 46000,
                }
            ],
        )
    )
    shop.execute(
        update(OrderItem)
        .where(OrderItem.order_id == oid)
        .values(
            qty=1,
            unit_price_cents=23000,
            paid_cents=19000,
        )
    )
    order = get_order_detail(shop, oid)
    assert order is not None
    config = load_policy_config()
    assert single_item_refundable_cents(shop, order, "paid-headset", config) == 15000
    shop.execute(
        update(OrderItem).where(OrderItem.item_id == "paid-pouches").values(refunded_cents=15000)
    )
    shop.add(
        AfterSales(
            after_sales_id="returned",
            order_id=oid,
            item_id="paid-pouches",
            after_sales_type="RETURN_REFUND",
            refund_cents=15000,
            status="CLOSED",
            refund_id="settled",
        )
    )
    shop.flush()
    result = cash(shop, order=oid, item="paid-headset")
    assert (result.decision, result.facts["refund_cents"]) == ("require_human", 23000)
    assert result.facts["amount_source"] == "single_item_quote"
    off = config.model_copy(update={"clawback_broken_full_reduction": False})
    assert cash(shop, order=oid, item="paid-headset", policy=off).facts["refund_cents"] == 19000
    # A partial cash-only refund leaves the other product with the buyer.
    shop.execute(
        update(AfterSales)
        .where(AfterSales.after_sales_id == "returned")
        .values(after_sales_type="REFUND_ONLY", full_line_refund=False)
    )
    assert cash(shop, order=oid, item="paid-headset").facts["refund_cents"] == 15000


def test_category_promotion_and_cash_reservation_through_settlement(shop: Session) -> None:
    oid = "awaiting-dispatch"
    shop.execute(
        update(Order)
        .where(Order.order_id == oid)
        .values(
            paid_cents=18000,
            applied_promotions=[
                {
                    "promotion_id": "audio-only",
                    "promotion_type": "full_reduction",
                    "shop_id": "audio",
                    "applicable_category": "audio",
                    "min_spend_cents": 20000,
                    "discount_cents": 5000,
                }
            ],
        )
    )
    shop.execute(
        update(OrderItem).where(OrderItem.item_id == "paid-headset").values(paid_cents=7500)
    )
    shop.add(
        OrderItem(
            order_id=oid,
            item_id="second-headset",
            sku_id="black",
            qty=1,
            unit_price_cents=10000,
            paid_cents=7500,
        )
    )
    shop.commit()
    policy = load_policy_config()

    def quote(item_id: str) -> int:
        order = get_order_detail(shop, oid)
        assert order is not None
        return single_item_refundable_cents(shop, order, item_id, policy)

    assert quote("paid-pouches") == 3000
    assert quote("paid-headset") == 5000
    case = create_after_sales_request(
        shop,
        idempotency_key="reserve",
        order_id=oid,
        item_id="paid-headset",
        expected_order_version=1,
        after_sales_type="REFUND_ONLY",
        refund_cents=2000,
        reason="partial cash refund",
    )
    assert quote("paid-headset") == 3000
    advance_after_sales_status(
        shop,
        idempotency_key="approve",
        after_sales_id=case.entity_id,
        expected_version=1,
        target_status="APPROVED",
    )
    advance_after_sales_status(
        shop,
        idempotency_key="settle",
        after_sales_id=case.entity_id,
        expected_version=2,
        target_status="REFUNDED",
    )
    assert quote("paid-headset") == 3000
