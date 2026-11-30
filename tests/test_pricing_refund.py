from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.config import load_policy_config
from shoppilot.contracts.dto import AfterSalesStatus
from shoppilot.contracts.errors import ShopPilotDomainError
from shoppilot.contracts.policy import ReasonCode, RefundQuote
from shoppilot.db.models import AfterSales, Order, OrderItem
from shoppilot.db.seeder import demo_seed_path, reset_and_load_seed
from shoppilot.pricing.refund import calculate_refund_quote, compute_quote_hash, verify_refund_quote
from shoppilot.services.mutations import advance_after_sales_status, create_after_sales_request

NOW = datetime(2026, 1, 16, tzinfo=UTC)
IDS = ("A", "B", "C")


@pytest.fixture
def shop(db_session: Session) -> Session:
    reset_and_load_seed(db_session, demo_seed_path(), Settings(env="test"))
    db_session.add(
        Order(
            order_id="bundle",
            user_id="buyer",
            shop_id="audio",
            paid_cents=25600,
            shipping_cents=600,
            shipping_address="Test",
            status="DELIVERED",
            applied_promotions=[
                {
                    "promotion_id": "bundle-sale",
                    "promotion_type": "full_reduction",
                    "min_spend_cents": 30000,
                    "discount_cents": 5000,
                }
            ],
        )
    )
    db_session.flush()
    for key, paid in zip(IDS, (8334, 8333, 8333), strict=True):
        db_session.add(
            OrderItem(
                order_id="bundle",
                item_id=key,
                sku_id="white",
                qty=1,
                unit_price_cents=10000,
                paid_cents=paid,
            )
        )
    db_session.commit()
    return db_session


@pytest.mark.parametrize(
    "clawback,expected", [(True, (5000, 10000, 10000)), (False, (8334, 8333, 8333))]
)
def test_partial_returns_conserve_goods_and_freight(
    shop: Session, clawback: bool, expected: tuple[int, ...]
) -> None:
    config = load_policy_config().model_copy(
        update={"clawback_broken_full_reduction": clawback, "auto_refund_max_cents": 25000}
    )
    for version, (key, amount) in enumerate(zip(IDS, expected, strict=True), 1):
        quote = calculate_refund_quote(
            shop, order_id="bundle", item_ids=(key,), reason_code="DAMAGED", now=NOW, policy=config
        )
        assert quote.max_refundable_cents == amount
        assert quote.shipping_refund_cents == (600 if key == "C" else 0)
        verify_refund_quote(shop, quote, now=NOW + timedelta(seconds=1), policy=config)
        case = create_after_sales_request(
            shop,
            idempotency_key=key,
            order_id="bundle",
            item_id=key,
            expected_order_version=version,
            after_sales_type="RETURN_REFUND",
            reason="damaged",
            policy=config,
            reason_code="DAMAGED",
            refund_cents=amount,
            shipping_refund_cents=quote.shipping_refund_cents,
        )
        steps: tuple[AfterSalesStatus, ...] = (
            "APPROVED",
            "RETURNING",
            "RECEIVED",
            "REFUNDED",
            "CLOSED",
        )
        for case_version, status in enumerate(steps, 1):
            advance_after_sales_status(
                shop,
                after_sales_id=case.entity_id,
                expected_version=case_version,
                target_status=status,
                idempotency_key=f"{key}-{status}",
                return_tracking_no="track" if status == "RETURNING" else None,
            )
    assert (
        tuple(
            shop.scalars(
                select(OrderItem.refunded_cents)
                .where(OrderItem.order_id == "bundle")
                .order_by(OrderItem.item_id)
            )
        )
        == expected
    )
    with pytest.raises(ShopPilotDomainError):
        create_after_sales_request(
            shop,
            idempotency_key="extra",
            order_id="bundle",
            item_id="A",
            expected_order_version=4,
            after_sales_type="REFUND_ONLY",
            reason="extra",
            refund_cents=1,
        )


@pytest.mark.parametrize(
    "status,reason,insurance,freight,payer",
    [
        ("DELIVERED", "QUALITY_DEFECT", False, 600, "merchant"),
        ("DELIVERED", "DAMAGED", True, 600, "merchant"),
        ("DELIVERED", "NO_REASON", True, 0, "insurance"),
        ("DELIVERED", "NO_REASON", False, 0, "buyer"),
        ("PAID", "NO_REASON", False, 600, "buyer"),
    ],
)
def test_whole_order_shipping(
    shop: Session, status: str, reason: ReasonCode, insurance: bool, freight: int, payer: str
) -> None:
    shop.execute(
        update(Order)
        .where(Order.order_id == "bundle")
        .values(status=status, has_freight_insurance=insurance)
    )
    quote = calculate_refund_quote(shop, order_id="bundle", item_ids=IDS, reason_code=reason)
    assert (
        quote.max_refundable_cents,
        quote.shipping_refund_cents,
        quote.return_shipping_payer,
    ) == (25000, freight, payer)


def test_legacy_unsettled_return_with_excess_quote_requires_review(shop: Session) -> None:
    shop.add(
        AfterSales(
            after_sales_id="legacy-b",
            order_id="bundle",
            item_id="B",
            after_sales_type="RETURN_REFUND",
            refund_cents=10000,
            status="RECEIVED",
            reason_code="DAMAGED",
            return_tracking_no="old-tracking",
        )
    )
    shop.commit()
    with pytest.raises(ShopPilotDomainError, match="REFUND_HISTORY_REVIEW"):
        advance_after_sales_status(
            shop,
            after_sales_id="legacy-b",
            expected_version=1,
            target_status="REFUNDED",
            idempotency_key="settle-old",
        )
    case = shop.get(AfterSales, "legacy-b")
    line = shop.get(OrderItem, "B")
    assert case and (case.status, case.refund_id) == ("RECEIVED", None)
    assert line and line.refunded_cents == 0


def test_unshipped_whole_order_with_free_goods_refunds_paid_freight(shop: Session) -> None:
    shop.execute(
        update(Order)
        .where(Order.order_id == "bundle")
        .values(status="PAID", paid_cents=600, applied_promotions=[])
    )
    shop.execute(update(OrderItem).where(OrderItem.order_id == "bundle").values(paid_cents=0))
    quote = calculate_refund_quote(shop, order_id="bundle", item_ids=IDS, reason_code="NO_REASON")
    assert (quote.max_refundable_cents, quote.shipping_refund_cents) == (0, 600)


@pytest.mark.parametrize("version", [True, 1.0])
def test_quote_hash_rejects_coerced_versions(shop: Session, version: object) -> None:
    quote = calculate_refund_quote(shop, order_id="bundle", item_ids=IDS, reason_code="DAMAGED")
    payload = quote.model_dump(mode="json", exclude={"quote_hash"})
    with pytest.raises(ValidationError):
        compute_quote_hash({**payload, "order_version": version})


def test_multi_item_hash_and_authoritative_recheck(shop: Session) -> None:
    def quote_for(keys: tuple[str, ...]) -> RefundQuote:
        return calculate_refund_quote(
            shop, order_id="bundle", item_ids=keys, reason_code="DAMAGED", now=NOW
        )

    for invalid in ((), ("A", "A"), ("recent-headset",)):
        with pytest.raises(ShopPilotDomainError):
            quote_for(invalid)
    quote = quote_for(("B", "A"))
    assert quote == quote_for(("A", "B"))
    assert quote.max_refundable_cents == 15000
    with pytest.raises(ShopPilotDomainError):
        verify_refund_quote(shop, quote, now=quote.expires_at)
    tamper = quote.model_copy(update={"max_refundable_cents": 15001})
    for candidate in (
        tamper,
        tamper.model_copy(
            update={
                "quote_hash": compute_quote_hash(
                    tamper.model_dump(mode="json", exclude={"quote_hash"})
                )
            }
        ),
    ):
        with pytest.raises(ShopPilotDomainError):
            verify_refund_quote(shop, candidate, now=NOW)
    case = create_after_sales_request(
        shop,
        order_id="bundle",
        item_id="A",
        expected_order_version=1,
        after_sales_type="RETURN_REFUND",
        refund_cents=5000,
        reason="damage",
        idempotency_key="a",
    )
    with pytest.raises(ShopPilotDomainError):
        verify_refund_quote(shop, quote, now=NOW)
    reserved = quote_for(("B", "C"))
    assert quote_for(("B",)).max_refundable_cents == 5000
    assert (reserved.max_refundable_cents, reserved.shipping_refund_cents) == (15000, 0)
    advance_after_sales_status(
        shop,
        after_sales_id=case.entity_id,
        expected_version=1,
        target_status="CLOSED",
        idempotency_key="withdraw",
    )
    restored = quote_for(("B", "C"))
    assert reserved.order_version == restored.order_version
    assert restored.max_refundable_cents == 15000
    assert quote_for(("B",)).max_refundable_cents == 5000
    with pytest.raises(ShopPilotDomainError):
        verify_refund_quote(shop, reserved, now=NOW)
