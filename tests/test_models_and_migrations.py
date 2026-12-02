from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from typing import Annotated

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from shoppilot.config import Settings
from shoppilot.contracts.dto import CouponDTO
from shoppilot.db.base import Base
from shoppilot.db.migrations import migration_config, upgrade_head
from shoppilot.db.models import (
    AfterSales,
    Coupon,
    DisputeTicket,
    IdempotencyRecord,
    Order,
    OrderItem,
    Product,
    Shipment,
    Sku,
    User,
    UserCoupon,
)
from shoppilot.db.seeder import demo_seed_path, reset_and_load_seed
from shoppilot.db.session import create_db_engine, get_db_session
from shoppilot.db.snapshot import export_db_snapshot

MIGRATED_TABLES = {
    "users",
    "products",
    "skus",
    "coupons",
    "user_coupons",
    "orders",
    "order_items",
    "shipments",
    "after_sales",
    "dispute_tickets",
    "idempotency_records",
    "guardrail_audit_logs",
    "qa_reports",
    "eval_batch_runs",
    "eval_trial_records",
    "sessions",
    "session_messages",
    "handoff_packages",
    "human_decision_audits",
    "service_tasks",
    "business_events",
    "task_notifications",
}


@pytest.fixture
def engine(tmp_db_url: str) -> Iterator[Engine]:
    db = create_db_engine(tmp_db_url)
    try:
        yield db
    finally:
        db.dispose()


def test_upgrade_downgrade_and_reapply(tmp_db_url: str, engine: Engine) -> None:
    upgrade_head(tmp_db_url)
    upgrade_head(tmp_db_url)
    with engine.connect() as conn:
        assert set(inspect(conn).get_table_names()) == MIGRATED_TABLES | {"alembic_version"}
        context = MigrationContext.configure(conn)
        assert context.get_current_revision() == "0008_eval_benchmark_runs"
        assert compare_metadata(context, Base.metadata) == []
    command.downgrade(migration_config(tmp_db_url), "0001_init")
    with engine.connect() as conn:
        assert MigrationContext.configure(conn).get_current_revision() == "0001_init"
    command.downgrade(migration_config(tmp_db_url), "base")
    with engine.connect() as conn:
        assert set(inspect(conn).get_table_names()) <= {"alembic_version"}
        assert MigrationContext.configure(conn).get_current_revision() is None
    upgrade_head(tmp_db_url)
    with engine.connect() as conn:
        assert set(inspect(conn).get_table_names()) == MIGRATED_TABLES | {"alembic_version"}
        assert (
            MigrationContext.configure(conn).get_current_revision()
            == "0008_eval_benchmark_runs"
        )


def test_refund_limit_migration_preserves_populated_order_history(
    tmp_db_url: str, engine: Engine
) -> None:
    config = migration_config(tmp_db_url)
    command.upgrade(config, "head")
    with Session(engine) as session:
        reset_and_load_seed(session, demo_seed_path(), Settings(env="test"))
        before = export_db_snapshot(session)
    command.downgrade(config, "0002_policy_pricing")
    command.upgrade(config, "head")
    command.downgrade(config, "0002_policy_pricing")
    command.upgrade(config, "head")
    with Session(engine) as session:
        assert export_db_snapshot(session) == before
        assert session.execute(text("PRAGMA foreign_key_check")).all() == []

        # A legal post-upgrade refund may exceed the historical allocated payment.
        line = session.get(OrderItem, "paid-headset")
        assert line is not None
        line.refunded_cents = line.unit_price_cents * line.qty
        session.commit()
        after_refund = export_db_snapshot(session)
    command.downgrade(config, "0003_refund_limits")
    with pytest.raises(ValueError, match="cannot restore the old cap"):
        command.downgrade(config, "0002_policy_pricing")
    with Session(engine) as session:
        assert MigrationContext.configure(session.connection()).get_current_revision() == (
            "0003_refund_limits"
        )
    command.upgrade(config, "head")
    with Session(engine) as session:
        assert export_db_snapshot(session) == after_refund


@pytest.mark.parametrize(
    ("refund", "discounted", "expected"),
    [
        (1500, True, True),
        (300, False, False),
        (300, True, None),
    ],
)
def test_legacy_cash_disposition_preserves_money(
    tmp_db_url: str,
    engine: Engine,
    refund: int,
    discounted: bool,
    expected: bool | None,
) -> None:
    config = migration_config(tmp_db_url)
    command.upgrade(config, "head")
    with Session(engine) as session:
        reset_and_load_seed(session, demo_seed_path(), Settings(env="test"))
    command.downgrade(config, "0003_refund_limits")
    with engine.begin() as conn:
        conn.execute(text("UPDATE after_sales SET refund_cents=:amount"), {"amount": refund})
        conn.execute(
            text("UPDATE order_items SET refunded_cents=:amount WHERE item_id='older-pouch'"),
            {"amount": refund},
        )
        if discounted:
            conn.execute(
                text(
                    "UPDATE orders SET applied_promotions=:promos WHERE order_id='older-delivery'"
                ),
                {
                    "promos": (
                        '[{"promotion_id":"sale","promotion_type":"full_reduction",'
                        '"discount_cents":500}]'
                    )
                },
            )
    command.upgrade(config, "head")
    with Session(engine) as session:
        case = session.get(AfterSales, "partial-refund")
        assert case and (case.full_line_refund, case.refund_cents) == (expected, refund)
        assert case.refund_id == "demo-refund"


def test_sqlite_settings_on_independent_connections(engine: Engine) -> None:
    with engine.connect() as first, engine.connect() as second:
        for conn in (first, second):
            assert conn.scalar(text("PRAGMA foreign_keys")) == 1
            assert conn.scalar(text("PRAGMA journal_mode")) == "wal"
            assert conn.scalar(text("PRAGMA busy_timeout")) == 5000


def order(order_id: str, user_id: str) -> Order:
    return Order(
        order_id=order_id,
        user_id=user_id,
        shop_id="shop",
        status="PAID",
        paid_cents=500,
        shipping_cents=0,
        shipping_address="Address",
    )


def test_orphan_order_refused(db_session: Session) -> None:
    db_session.add(order("orphan", "missing"))
    with pytest.raises(IntegrityError, match="FOREIGN KEY"):
        db_session.flush()


@pytest.mark.parametrize("price", [-1, 10.5, "not-money"])
def test_database_rejects_invalid_prices(db_session: Session, price: object) -> None:
    db_session.add(
        Product(
            product_id="p",
            shop_id="shop",
            name="Headphones",
            category="audio",
            return_policy_tag="seven_day_no_reason",
        )
    )
    db_session.flush()
    # Raw SQL exercises storage constraints independently of DTO validation.
    with pytest.raises(IntegrityError, match="CHECK"):
        db_session.execute(
            text(
                "INSERT INTO skus (sku_id, product_id, specs, price_cents, available_stock, "
                "frozen_stock, dispatch_within_hours) VALUES ('s','p','{}',:price,1,0,24)"
            ),
            {"price": price},
        )


def test_domain_rows_round_trip(db_session: Session) -> None:
    now = datetime(2026, 11, 30, 10, tzinfo=timezone(timedelta(hours=8)))
    db_session.add_all(
        [
            User(user_id="buyer", name="Buyer", vip_level="vip"),
            Product(
                product_id="p",
                shop_id="shop",
                name="Headphones",
                category="audio",
                return_policy_tag="seven_day_no_reason",
            ),
            Coupon(
                coupon_id="c",
                coupon_type="shop",
                shop_id="shop",
                min_spend_cents=100,
                pay_rate_bps=9000,
                mutex_group="audio",
                valid_from=now,
                valid_until=now + timedelta(days=3),
            ),
        ]
    )
    db_session.flush()
    db_session.add_all(
        [
            order("o", "buyer"),
            Sku(
                sku_id="s",
                product_id="p",
                price_cents=500,
                specs={"color": "black"},
                available_stock=3,
                frozen_stock=1,
                dispatch_within_hours=24,
            ),
            UserCoupon(user_coupon_id="uc", user_id="buyer", coupon_id="c", is_redeemed=True),
        ]
    )
    db_session.flush()
    db_session.add(
        OrderItem(
            item_id="line",
            order_id="o",
            sku_id="s",
            qty=1,
            unit_price_cents=500,
            paid_cents=500,
            refunded_cents=0,
        )
    )
    db_session.flush()
    db_session.add_all(
        [
            Shipment(
                tracking_no="track",
                order_id="o",
                carrier="carrier",
                status="signed",
                events=[{"description": "signed"}],
                anomaly="none",
            ),
            AfterSales(
                after_sales_id="a",
                order_id="o",
                item_id="line",
                after_sales_type="REFUND_ONLY",
                refund_cents=500,
                status="REFUNDED",
                refund_id="refund",
            ),
            DisputeTicket(
                ticket_id="d",
                order_id="o",
                user_id="buyer",
                category="damage",
                summary="damaged",
                evidence_refs=["image"],
                status="open",
            ),
            IdempotencyRecord(
                idempotency_key="key",
                operation="apply",
                request_hash="hash",
                response_snapshot_json={"entity_id": "a"},
            ),
        ]
    )
    db_session.commit()
    db_session.expunge_all()
    assert db_session.scalars(select(Sku.specs)).one() == {"color": "black"}
    assert db_session.scalars(select(UserCoupon.is_redeemed)).one() is True
    coupon = CouponDTO.model_validate(db_session.scalars(select(Coupon)).one())
    assert coupon.pay_rate_bps == 9000
    assert coupon.valid_from == now.astimezone(UTC)
    assert db_session.scalars(select(AfterSales.refund_id)).one() == "refund"
    assert db_session.scalars(select(Shipment.events)).one() == [{"description": "signed"}]
    assert db_session.scalars(select(DisputeTicket.evidence_refs)).one() == ["image"]
    assert db_session.scalars(select(Order.version)).one() == 1
    assert db_session.scalars(select(IdempotencyRecord.response_snapshot_json)).one() == {
        "entity_id": "a"
    }
    db_session.add(order("other", "buyer"))
    db_session.flush()
    with pytest.raises(IntegrityError, match="FOREIGN KEY"):
        db_session.add(
            AfterSales(
                after_sales_id="wrong",
                order_id="other",
                item_id="line",
                after_sales_type="REFUND_ONLY",
                refund_cents=1,
                status="APPLIED",
            )
        )
        db_session.flush()


def test_fixed_coupon_amount_survives_storage(db_session: Session) -> None:
    now = datetime.now(UTC)
    db_session.add(
        Coupon(
            coupon_id="fixed",
            coupon_type="full_reduction",
            min_spend_cents=500,
            discount_cents=100,
            valid_from=now,
            valid_until=now + timedelta(days=1),
        )
    )
    db_session.commit()
    coupon = CouponDTO.model_validate(db_session.scalars(select(Coupon)).one())
    assert (coupon.discount_cents, coupon.pay_rate_bps) == (100, None)


@pytest.mark.parametrize(("cents", "rate"), [(100, 9000), (None, None), (None, 10001)])
def test_coupon_has_one_valid_discount(
    db_session: Session, cents: int | None, rate: int | None
) -> None:
    now = datetime.now(UTC)
    db_session.add(
        Coupon(
            coupon_id="c",
            coupon_type="platform",
            min_spend_cents=0,
            discount_cents=cents,
            pay_rate_bps=rate,
            valid_from=now,
            valid_until=now + timedelta(days=1),
        )
    )
    with pytest.raises(IntegrityError, match="CHECK"):
        db_session.flush()


@pytest.mark.parametrize(("coupon_type", "shop_id"), [("shop", None), ("platform", "shop")])
def test_coupon_shop_binding_constraints(
    db_session: Session, coupon_type: str, shop_id: str | None
) -> None:
    now = datetime.now(UTC)
    db_session.add(
        Coupon(
            coupon_id="bad-scope",
            coupon_type=coupon_type,
            shop_id=shop_id,
            min_spend_cents=0,
            discount_cents=100,
            valid_from=now,
            valid_until=now + timedelta(days=1),
        )
    )
    with pytest.raises(IntegrityError, match="CHECK"):
        db_session.flush()


def test_order_item_refund_cannot_exceed_gross_price(db_session: Session) -> None:
    db_session.add_all(
        [
            User(user_id="buyer", name="Buyer", vip_level="regular"),
            Product(
                product_id="p",
                shop_id="shop",
                name="Item",
                category="audio",
                return_policy_tag="seven_day_no_reason",
            ),
        ]
    )
    db_session.flush()
    db_session.add_all(
        [
            order("o", "buyer"),
            Sku(
                sku_id="s",
                product_id="p",
                price_cents=500,
                specs={},
                available_stock=1,
                frozen_stock=0,
                dispatch_within_hours=24,
            ),
        ]
    )
    db_session.flush()
    db_session.add(
        OrderItem(
            item_id="line",
            order_id="o",
            sku_id="s",
            qty=1,
            unit_price_cents=500,
            paid_cents=400,
            refunded_cents=501,
        )
    )
    with pytest.raises(IntegrityError, match="CHECK"):
        db_session.flush()


def test_idempotency_is_scoped_to_operation(db_session: Session) -> None:
    for operation in ("apply", "advance"):
        db_session.add(
            IdempotencyRecord(
                idempotency_key="key",
                operation=operation,
                request_hash="hash",
                response_snapshot_json={},
            )
        )
    db_session.commit()
    db_session.add(
        IdempotencyRecord(
            idempotency_key="key",
            operation="apply",
            request_hash="other",
            response_snapshot_json={},
        )
    )
    with pytest.raises(IntegrityError, match="UNIQUE"):
        db_session.flush()


def test_request_session_reads_migrated_database_and_rolls_back_uncommitted_work(
    engine: Engine,
    tmp_db_url: str,
) -> None:
    upgrade_head(tmp_db_url)
    app = FastAPI()
    app.state.db_engine = engine

    @app.get("/")
    def transient_user(session: Annotated[Session, Depends(get_db_session)]) -> str:
        session.add(User(user_id="transient", name="Test", vip_level="standard"))
        session.flush()
        return session.scalars(select(User.user_id)).one()

    with TestClient(app) as client:
        assert client.get("/").json() == "transient"
        assert client.get("/").json() == "transient"
    with Session(engine) as session:
        assert session.get(User, "transient") is None
