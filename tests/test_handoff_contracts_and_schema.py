"""Handoff contracts, schema isolation and the lifecycle seed."""

from datetime import UTC, datetime

import pytest
from alembic.migration import MigrationContext
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from shoppilot.api.error_handlers import register_error_handlers
from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.events import BusinessEventRequest
from shoppilot.contracts.fsm import ChatRequest
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.handoff import HumanDecideRequest
from shoppilot.db.migrations import migration_config, upgrade_head
from shoppilot.db.models import (
    AfterSales,
    BusinessEventRecord,
    Order,
    ServiceTask,
    Shipment,
    SupportSession,
    TaskNotification,
    User,
)
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.session import create_db_engine
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.guardrails.output_rules import inspect_output_rules

_NOW = datetime(2026, 1, 15, 12, tzinfo=UTC)


def test_event_and_decision_contracts_reject_incomplete_payloads() -> None:
    with pytest.raises(ValidationError):
        BusinessEventRequest(
            event_id="evt-1",
            event_type="LOGISTICS_EXCEPTION",
            occurred_at=_NOW,
            order_id="transit-cable",
            tracking_no="transit-track",
        )
    with pytest.raises(ValidationError):
        BusinessEventRequest(
            event_id="evt-1",
            event_type="LOGISTICS_EXCEPTION",
            occurred_at=_NOW,
            order_id="transit-cable",
            tracking_no="transit-track",
            anomaly="none",
        )
    with pytest.raises(ValidationError):
        BusinessEventRequest(
            event_id="evt-2",
            event_type="REFUND_CREDITED",
            occurred_at=_NOW,
            after_sales_id="returning-buds",
        )
    with pytest.raises(ValidationError):
        BusinessEventRequest(
            event_id="evt-3",
            event_type="MERCHANT_APPROVED",
            occurred_at=_NOW,
            order_id="return-buds",
        )
    with pytest.raises(ValidationError):
        HumanDecideRequest(human_agent_id="agent-1", decision="approve", reason="within-policy")
    with pytest.raises(ValidationError):
        HumanDecideRequest(
            human_agent_id="agent-1",
            decision="reject",
            reason="outside-policy",
            approved_refund_cents=100,
        )


def test_existing_chat_request_remains_valid_and_omits_new_fields() -> None:
    request = ChatRequest.model_validate(
        {"session_id": "s-1", "user_id": "buyer", "message": "查物流"}
    )
    dumped = request.model_dump(mode="json", exclude_none=True)
    assert dumped == {
        "session_id": "s-1",
        "user_id": "buyer",
        "message": "查物流",
        "attachments": [],
    }
    assert "wakeup_notification_id" not in dumped
    assert "resume_service_task_id" not in dumped


def test_new_codes_are_http_mapped_and_kept_out_of_buyer_text() -> None:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/locked")
    def locked() -> None:
        raise ShopPilotDomainError(ErrorCode.OWNERSHIP_LOCKED, "busy")

    @app.get("/forbidden")
    def forbidden() -> None:
        raise ShopPilotDomainError(ErrorCode.FORBIDDEN_ACCESS, "denied")

    client = TestClient(app)
    assert client.get("/locked").status_code == 409
    assert client.get("/locked").json()["error_code"] == "OWNERSHIP_LOCKED"
    assert client.get("/forbidden").status_code == 403
    assert client.get("/forbidden").json()["error_code"] == "FORBIDDEN_ACCESS"
    facts = OutputFactContext(fsm_state="INIT")
    assert inspect_output_rules("当前是 OWNERSHIP_LOCKED。", facts) == "INTERNAL_LEAK"
    assert inspect_output_rules("结果是 FORBIDDEN_ACCESS。", facts) == "INTERNAL_LEAK"


def test_handoff_settings_reject_invalid_bounds_and_hide_tokens() -> None:
    with pytest.raises(ValidationError):
        Settings(env="test", handoff_max_consecutive_clarifies=0)
    with pytest.raises(ValidationError):
        Settings(env="test", handoff_sentiment_appease_turns=-1)
    settings = Settings(
        env="test",
        desk_api_token=SecretStr("desk-secret"),
        events_api_token=SecretStr("event-secret"),
    )
    dumped = settings.model_dump()
    assert "desk_api_token" not in dumped
    assert "events_api_token" not in dumped
    assert "desk-secret" not in repr(settings)


def test_revision_0006_recreates_handoff_tables_after_downgrade(tmp_db_url: str) -> None:
    upgrade_head(tmp_db_url)
    config = migration_config(tmp_db_url)
    command.downgrade(config, "0005_guardrail_audit_logs")
    engine = create_db_engine(tmp_db_url)
    try:
        with engine.connect() as conn:
            names = set(inspect(conn).get_table_names())
            assert "sessions" not in names
            assert "service_tasks" not in names
            assert MigrationContext.configure(conn).get_current_revision() == (
                "0005_guardrail_audit_logs"
            )
        command.upgrade(config, "0006_handoff_and_service_tasks")
        with engine.connect() as conn:
            context = MigrationContext.configure(conn)
            assert context.get_current_revision() == "0006_handoff_and_service_tasks"
            assert {"sessions", "service_tasks"}.issubset(inspect(conn).get_table_names())
            assert "qa_reports" not in inspect(conn).get_table_names()
    finally:
        engine.dispose()


def test_lifecycle_seed_keeps_returning_case_without_a_service_task(
    db_session: Session, tmp_db_url: str
) -> None:
    settings = Settings(env="test", db_url=tmp_db_url)
    reset_and_load_seed(db_session, builtin_seed_path(BuiltinSeed.HANDOFF_LIFECYCLE), settings)
    orders = dict(db_session.execute(select(Order.order_id, Order.paid_cents)).all())
    assert orders["limit-camera"] == 35000
    assert orders["member-order"] == 12900
    case = db_session.get(AfterSales, "returning-buds")
    assert case is not None
    assert case.status == "RETURNING"
    assert case.refund_cents == 12900
    assert db_session.scalars(select(ServiceTask.task_id)).all() == []
    shipment = db_session.get(Shipment, "transit-track")
    assert shipment is not None and shipment.anomaly == "none"


def test_checks_reject_bad_ownership_and_duplicate_audiences(
    db_session: Session, tmp_db_url: str
) -> None:
    settings = Settings(env="test", db_url=tmp_db_url)
    reset_and_load_seed(db_session, builtin_seed_path(BuiltinSeed.HANDOFF_LIFECYCLE), settings)
    db_session.add(
        SupportSession(
            session_id="s-1",
            user_id="buyer",
            ownership_state="CLOSED",
            ownership_version=1,
            consecutive_clarify_count=0,
            sentiment_escalation_turns=0,
        )
    )
    with pytest.raises(IntegrityError, match="ck_sessions_ownership_state"):
        db_session.commit()
    db_session.rollback()
    db_session.add(
        SupportSession(
            session_id="s-1",
            user_id="buyer",
            ownership_state="AI_ACTIVE",
            ownership_version=1,
            consecutive_clarify_count=0,
            sentiment_escalation_turns=0,
        )
    )
    db_session.add(
        ServiceTask(
            task_id="task-1",
            user_id="buyer",
            domain="order",
            goal="track",
            conversation_state="ACTIVE",
            application_state="NOT_APPLIED",
            fulfillment_state="NONE",
            settlement_state="NONE",
            order_version_snapshot=1,
            summary="",
        )
    )
    db_session.add(
        BusinessEventRecord(
            event_id="evt-1",
            event_type="LOGISTICS_EXCEPTION",
            occurred_at=_NOW,
            order_id="transit-cable",
            tracking_no="transit-track",
            anomaly="delayed",
        )
    )
    db_session.flush()
    shared = {
        "event_id": "evt-1",
        "task_id": "task-1",
        "user_id": "buyer",
        "audience": "buyer",
        "message": "物流延误",
    }
    db_session.add(TaskNotification(notification_id="n-1", **shared))
    db_session.add(TaskNotification(notification_id="n-2", **shared))
    with pytest.raises(IntegrityError, match="UNIQUE constraint failed"):
        db_session.commit()


def test_snapshot_hides_operational_rows_and_reset_clears_them(
    db_session: Session, tmp_db_url: str
) -> None:
    settings = Settings(env="test", db_url=tmp_db_url)
    db_session.add(User(user_id="buyer", name="林宁", vip_level="regular"))
    db_session.flush()
    db_session.add(
        SupportSession(
            session_id="s-1",
            user_id="buyer",
            ownership_state="AI_ACTIVE",
            ownership_version=1,
            consecutive_clarify_count=0,
            sentiment_escalation_turns=0,
        )
    )
    db_session.commit()
    hidden = export_db_snapshot(db_session)
    visible = export_db_snapshot(db_session, include_operational=True)
    assert "sessions" not in hidden
    assert "service_tasks" in hidden
    assert visible["sessions"]["s-1"]["ownership_state"] == "AI_ACTIVE"
    reset_and_load_seed(db_session, builtin_seed_path(BuiltinSeed.HANDOFF_LIFECYCLE), settings)
    after = export_db_snapshot(db_session, include_operational=True)
    assert after["sessions"] == {}
    assert after["orders"]["limit-camera"]["paid_cents"] == 35000
