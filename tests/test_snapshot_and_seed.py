import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.models import IdempotencyRecord, Order, User
from shoppilot.db.seed_schema import BusinessSeedFile
from shoppilot.db.seeder import reset_and_load_seed
from shoppilot.db.snapshot import (
    _json_value,
    compute_db_state_hash,
    diff_db_snapshots,
    export_db_snapshot,
)
from shoppilot.services.mutations import (
    cancel_order,
    create_after_sales_request,
    update_shipping_address,
)
from shoppilot.services.queries_catalog import get_sku_detail, list_user_coupons
from shoppilot.services.queries_orders import get_order_detail

DEMO = Path(__file__).resolve().parents[1] / "seeds" / "demo_base.yaml"


@pytest.fixture
def settings(tmp_db_url: str) -> Settings:
    return Settings(env="test", db_url=tmp_db_url)


def test_demo_exercises_business_queries_at_its_anchor(
    db_session: Session, settings: Settings
) -> None:
    result = reset_and_load_seed(db_session, DEMO, settings)
    assert result.row_counts == {
        "users": 2,
        "products": 2,
        "skus": 3,
        "coupons": 2,
        "user_coupons": 3,
        "orders": 4,
        "order_items": 5,
        "shipments": 3,
        "after_sales": 1,
        "dispute_tickets": 1,
        "idempotency_records": 0,
    }
    sku = get_sku_detail(db_session, "black")
    assert sku is not None and sku.available_stock == 0
    assert [alt.sku_id for alt in sku.alternatives] == ["white"]
    coupons = list_user_coupons(db_session, "member", now=result.anchor_time)
    assert coupons is not None
    assert {c.mutex_group for c in coupons} == {"audio-offer"}
    assert {c.discount_cents for c in coupons} == {None, 500}
    assert set(db_session.scalars(select(User.vip_level))) == {"vip", "regular"}
    paid = get_order_detail(db_session, "awaiting-dispatch")
    assert paid and len(paid.items) == 2 and sum(item.qty for item in paid.items) == 3
    delayed = get_order_detail(db_session, "delayed-parcel")
    assert delayed and delayed.shipments[0].anomaly == "delayed"
    for key, days in [("recent-delivery", 3), ("older-delivery", 10)]:
        order = get_order_detail(db_session, key)
        assert order and order.delivered_at == result.anchor_time - timedelta(days=days)


def test_field_diff_after_real_writes_and_reset(db_session: Session, settings: Settings) -> None:
    initial = reset_and_load_seed(db_session, DEMO, settings)
    before = export_db_snapshot(db_session)
    assert "idempotency_records" not in before and "alembic_version" not in before
    assert list(before) == sorted(before)
    assert list(before["orders"]) == sorted(before["orders"])
    assert "created_at" not in before["orders"]["awaiting-dispatch"]
    assert initial.db_state_hash == compute_db_state_hash(before)
    full = export_db_snapshot(db_session, ignore_fields=())
    change = update_shipping_address(
        db_session,
        idempotency_key="change",
        order_id="awaiting-dispatch",
        expected_version=1,
        new_address="演练地址丙",
    )
    assert change.new_version == 2
    case = create_after_sales_request(
        db_session,
        idempotency_key="case",
        order_id="awaiting-dispatch",
        item_id="paid-headset",
        expected_order_version=2,
        after_sales_type="REFUND_ONLY",
        refund_cents=50,
        reason="演练",
    )
    after = export_db_snapshot(db_session)
    diff = diff_db_snapshots(before, after)
    assert set(diff) == {"orders", "after_sales", "service_tasks"}
    (task,) = diff["service_tasks"].values()
    assert task["operation"] == "added"
    assert task["fields"]["after_sales_id"] == {"before": None, "after": case.entity_id}
    assert task["fields"]["fulfillment_state"] == {"before": None, "after": "NONE"}
    assert task["fields"]["settlement_state"] == {"before": None, "after": "PENDING"}
    assert diff["orders"] == {
        "awaiting-dispatch": {
            "operation": "updated",
            "fields": {
                "shipping_address": {"before": "演练地址甲", "after": "演练地址丙"},
                "version": {"before": 1, "after": 3},
            },
        }
    }
    assert set(diff["after_sales"]) == {case.entity_id}
    added = diff["after_sales"][case.entity_id]
    assert added["operation"] == "added"
    assert added["fields"]["refund_cents"] == {"before": None, "after": 50}
    assert diff_db_snapshots(after, before)["after_sales"][case.entity_id]["operation"] == "removed"
    assert compute_db_state_hash(after) != initial.db_state_hash
    audit = export_db_snapshot(db_session, include_idempotency=True)
    assert len(audit["idempotency_records"]) == 2
    assert compute_db_state_hash(audit) != compute_db_state_hash(after)
    repeated = reset_and_load_seed(db_session, DEMO, settings)
    assert repeated == initial and export_db_snapshot(db_session, ignore_fields=()) == full
    assert diff_db_snapshots(before, export_db_snapshot(db_session)) == {}
    assert db_session.scalar(select(func.count()).select_from(IdempotencyRecord)) == 0


def test_cancel_diff_includes_status_and_inventory(db_session: Session, settings: Settings) -> None:
    reset_and_load_seed(db_session, DEMO, settings)
    before = export_db_snapshot(db_session)
    cancel_order(
        db_session,
        idempotency_key="cancel",
        order_id="awaiting-dispatch",
        expected_version=1,
        reason="演练取消",
    )
    changes = diff_db_snapshots(before, export_db_snapshot(db_session))
    assert changes["orders"]["awaiting-dispatch"]["fields"]["status"] == {
        "before": "PAID",
        "after": "CANCELLED",
    }
    assert changes["orders"]["awaiting-dispatch"]["fields"]["cancel_reason"] == {
        "before": None,
        "after": "演练取消",
    }
    assert changes["skus"]["pouch"]["fields"]["available_stock"] == {"before": 20, "after": 22}


@pytest.mark.parametrize("env", ["local", "test", "eval"])
def test_json_input_and_row_order_have_same_hash(
    db_session: Session,
    settings: Settings,
    tmp_path: Path,
    env: str,
) -> None:
    data = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    initial = reset_and_load_seed(db_session, data, settings)
    data["users"].reverse()
    data["orders"].reverse()
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert (
        reset_and_load_seed(db_session, path, settings.model_copy(update={"env": env})) == initial
    )


def test_reject_prod_before_reading_source(
    db_session: Session, settings: Settings, tmp_path: Path
) -> None:
    reset_and_load_seed(db_session, DEMO, settings)
    before = export_db_snapshot(db_session)
    with pytest.raises(ShopPilotDomainError) as denied:
        reset_and_load_seed(db_session, tmp_path / "missing.yaml", Settings(env="prod"))
    assert denied.value.error_code == ErrorCode.FORBIDDEN_ENV
    assert export_db_snapshot(db_session) == before


@pytest.mark.parametrize(
    ("table", "field", "invalid"),
    [
        ("orders", "user_id", "missing"),
        ("after_sales", "item_id", "paid-headset"),
        ("dispute_tickets", "user_id", "buyer"),
        ("orders", "order_id", "delayed-parcel"),
        ("skus", "price_cents", 100.5),
        ("order_items", "paid_cents", True),
        ("coupons", "pay_rate_bps", 9000),
        ("order_items", "refunded_cents", 99999),
        ("orders", "shipping_cents", 1),
        ("orders", "paid_at", "2026-01-02T10:00:00Z"),
    ],
)
def test_invalid_seed_is_rejected_before_replacing_data(
    db_session: Session,
    settings: Settings,
    table: str,
    field: str,
    invalid: object,
) -> None:
    reset_and_load_seed(db_session, DEMO, settings)
    before = export_db_snapshot(db_session)
    data = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    data[table][0][field] = invalid
    with pytest.raises(ValidationError):
        BusinessSeedFile.model_validate(data)
    with pytest.raises(ValidationError):
        reset_and_load_seed(db_session, data, settings)
    assert export_db_snapshot(db_session) == before


def test_seed_accepts_above_allocation_but_enforces_shared_refund_budget() -> None:
    data = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    headset, pouch = data["order_items"][:2]
    headset["refunded_cents"] = 10000
    pouch["refunded_cents"] = 2400
    data["after_sales"].append(
        {
            "after_sales_id": "pending",
            "order_id": "awaiting-dispatch",
            "item_id": "paid-pouches",
            "after_sales_type": "REFUND_ONLY",
            "status": "APPROVED",
            "refund_cents": 100,
        }
    )
    seed = BusinessSeedFile.model_validate(data)
    assert seed.order_items[0].refunded_cents == 10000
    data["after_sales"][-1]["refund_cents"] += 1
    with pytest.raises(ValidationError, match="order balance"):
        BusinessSeedFile.model_validate(data)


def test_database_failure_rolls_back_entire_reset(db_session: Session, settings: Settings) -> None:
    reset_and_load_seed(db_session, DEMO, settings)
    update_shipping_address(
        db_session,
        idempotency_key="survives",
        order_id="awaiting-dispatch",
        expected_version=1,
        new_address="保留",
    )
    before = export_db_snapshot(db_session, include_idempotency=True)
    db_session.execute(
        text(
            "CREATE TRIGGER reject_seed BEFORE INSERT ON order_items "
            "BEGIN SELECT RAISE(ABORT, 'seed insert failed'); END"
        )
    )
    db_session.commit()
    with pytest.raises(IntegrityError, match="seed insert failed"):
        reset_and_load_seed(db_session, DEMO, settings)
    assert export_db_snapshot(db_session, include_idempotency=True) == before


def test_hash_and_composite_keys_are_unambiguous(db_session: Session, settings: Settings) -> None:
    reset_and_load_seed(db_session, DEMO, settings)
    for key, operation in [("a:b", "c"), ("a", "b:c")]:
        db_session.add(
            IdempotencyRecord(
                idempotency_key=key,
                operation=operation,
                request_hash="hash",
                response_snapshot_json={"z": True, "a": [1, None]},
            )
        )
    db_session.commit()
    snapshot = export_db_snapshot(db_session, include_idempotency=True, ignore_tables=("users",))
    assert "users" not in snapshot and "alembic_version" in snapshot
    assert set(snapshot["idempotency_records"]) == {'["a:b","c"]', '["a","b:c"]'}
    encoded = json.dumps(
        snapshot, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert compute_db_state_hash(snapshot) == hashlib.sha256(encoded).hexdigest()
    assert (
        db_session.scalar(select(Order.version).where(Order.order_id == "awaiting-dispatch")) == 1
    )
    assert _json_value(datetime(2026, 1, 15, 12, 0)) == _json_value(
        datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
    )
