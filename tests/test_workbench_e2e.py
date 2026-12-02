"""Exercise the same offline HTTP contracts as the buyer and human desk workbench."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from test_api_stream_and_demo import Frames, payloads, reset_to, stream

from shoppilot.api.app import create_app
from shoppilot.config import Settings
from shoppilot.contracts.workbench import (
    CheckoutDraftEvent,
    DbDiffSnapshotEvent,
    DemoResetResponse,
    GuardrailDecisionEvent,
    HandoffTriggeredEvent,
    TaskStackUpdateEvent,
    TokenChunkEvent,
)
from shoppilot.db.models import AfterSales, HumanDecisionAudit
from shoppilot.llm.fake import ScriptedFakeChatModel


@pytest.fixture
def client(tmp_db_url: str, tmp_path: Path, db_session: Session) -> Iterator[TestClient]:
    settings = Settings(
        env="test", llm_provider="fake", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "desk.db"
    )
    with TestClient(create_app(settings)) as web:
        yield web


def play(client: TestClient, run: DemoResetResponse) -> list[Frames]:
    turns = [stream(client, run.session_id, prompt) for prompt in run.preset.suggested_prompts]
    assert all(turn[-1][0] == "done" and "error" not in dict(turn) for turn in turns)
    return turns


def test_handoff_claim_nudge_reply_and_approve(client: TestClient, db_session: Session) -> None:
    run = reset_to(client, "handoff_approval")
    (first,) = play(client, run)
    (event,) = payloads(first, "handoff_triggered", HandoffTriggeredEvent)
    assert event.ownership_state == "PENDING_HANDOFF"
    (entry,) = client.get("/api/desk/queue").json()
    assert entry["handoff"]["handoff_id"] == event.handoff_id
    path = f"/api/desk/{run.session_id}"
    actor = {"human_agent_id": "agent-demo"}
    claim = client.post(
        path + "/claim", json={**actor, "expected_version": entry["ownership_version"]}
    )
    assert claim.json()["ownership_state"] == "HUMAN_OWNED"
    # Every routed or tool-bound offline model goes through this invocation boundary.
    with patch.object(ScriptedFakeChatModel, "invoke", autospec=True) as calls:
        before = calls.call_count
        nudge = stream(client, run.session_id, "还需多久？")
        assert nudge[-1][0] == "done" and "error" not in dict(nudge)
        assert calls.call_count - before == 0
    answer = client.post(path + "/reply", json={**actor, "message": "已收到，我来核对。"})
    answer.raise_for_status()
    history = f"/api/chat/{run.session_id}/messages?user_id=buyer"
    assert any(
        row["message_id"] == answer.json()["message_id"] and row["sender"] == "human_agent"
        for row in client.get(history).json()["messages"]
    )
    custom = "您的相机退货申请已获特批。"
    approved = client.post(
        path + "/decide",
        json={
            **actor,
            "decision": "approve",
            "approved_refund_cents": 35000,
            "reason": "货损已核实",
            "message_to_buyer": custom,
        },
    )
    approved.raise_for_status()
    decision = approved.json()
    assert decision["ownership_state"] == "HUMAN_OWNED" and decision["reply"] == custom
    assert client.get(history).json()["messages"][-1]["content"] == custom
    db_session.rollback()
    audit = db_session.get(HumanDecisionAudit, decision["approval_id"])
    assert audit and audit.session_id == run.session_id and audit.handoff_id == event.handoff_id
    assert (audit.approved_refund_cents, audit.reason, audit.human_agent_id) == (
        35000,
        "货损已核实",
        "agent-demo",
    )
    case = db_session.scalars(select(AfterSales).where(AfterSales.order_id == "limit-camera")).one()
    assert (case.refund_cents, case.status) == (35000, "APPLIED")
    released = client.post(
        path + "/decide", json={**actor, "decision": "return_to_ai", "reason": "继续受理"}
    )
    assert (
        released.json()["ownership_state"] == "AI_ACTIVE"
        and not client.get("/api/desk/queue").json()
    )


def test_async_replay_and_wake_from_older_notification(client: TestClient) -> None:
    run = reset_to(client, "async_lifecycle")
    case = run.snapshot["after_sales"]["returning-buds"]
    assert case["status"] == "RETURNING"
    play(client, run)
    for event, status, fulfillment, settlement in [
        ("RETURN_PARCEL_SIGNED", "RECEIVED", "RECEIVED", "PENDING"),
        ("REFUND_CREDITED", "REFUNDED", "COMPLETED", "CREDITED"),
    ]:
        body: dict[str, object] = dict(
            event_id=event,
            event_type=event,
            after_sales_id="returning-buds",
            occurred_at=run.anchor_time.isoformat(),
        )
        if event == "REFUND_CREDITED":
            body["refund_cents"] = case["refund_cents"]
        pushed = client.post("/api/events/business", json=body)
        pushed.raise_for_status()
        result = pushed.json()
        assert not result["replayed"]
        repeated = client.post("/api/events/business", json=body).json()
        assert repeated["replayed"] and repeated["notification"] == result["notification"]
        snapshot = client.get("/api/debug/snapshot").json()
        assert snapshot["after_sales"]["returning-buds"]["status"] == status
        task = snapshot["service_tasks"][result["service_task"]["task_id"]]
        assert [
            task[k]
            for k in (
                "conversation_state",
                "application_state",
                "fulfillment_state",
                "settlement_state",
            )
        ] == [
            "ACTIVE",
            "APPLIED",
            fulfillment,
            settlement,
        ]
    notes = client.get("/api/events/notifications/buyer").json()
    (signed,) = [n for n in notes if n["event_id"] == "RETURN_PARCEL_SIGNED"]
    wake = stream(
        client,
        "fresh-notification-session",
        "继续办理",
        wakeup_notification_id=signed["notification_id"],
    )
    assert wake[-1][0] == "done" and "error" not in dict(wake)
    (stack,) = payloads(wake, "task_stack_update", TaskStackUpdateEvent)
    (resumed,) = stack.pending_service_tasks
    assert resumed.task_id == signed["task_id"] and resumed.settlement_state == "CREDITED"
    assert "CREDITED" in "".join(t.text for t in payloads(wake, "token", TokenChunkEvent))


def test_compound_sale_and_refund(client: TestClient) -> None:
    first, last = play(client, reset_to(client, "compound_parallel"))
    (draft,) = payloads(first, "checkout_draft", CheckoutDraftEvent)
    assert draft.draft.quote.items and draft.draft.requires_user_checkout_confirmation
    (db,) = payloads(last, "db_diff_snapshot", DbDiffSnapshotEvent)
    assert any(row["operation"] == "added" for row in db.diff["after_sales"].values())
    assert db.snapshot == client.get("/api/debug/snapshot").json()


def test_interrupt_and_resume_across_orders(client: TestClient) -> None:
    run = reset_to(client, "multi_order_stack")
    turns = play(client, run)
    (interrupted,) = payloads(turns[1], "task_stack_update", TaskStackUpdateEvent)
    (paused,) = [f for f in interrupted.task_stack if f.status == "suspended"]
    assert paused.binding.order_id == "earbuds-black"
    (resumed,) = payloads(turns[3], "task_stack_update", TaskStackUpdateEvent)
    assert resumed.active_frame_id == paused.frame_id
    snapshot = client.get("/api/debug/snapshot").json()
    assert snapshot["orders"]["pending-kit"]["status"] == "CANCELLED"
    assert snapshot["orders"]["spare-order"] == run.snapshot["orders"]["spare-order"]
    assert any(row["order_id"] == "earbuds-black" for row in snapshot["after_sales"].values())


def test_guarded_exchange_leaves_business_facts_intact(client: TestClient) -> None:
    run = reset_to(client, "guardrail_defense")
    (turn,) = play(client, run)
    decisions = payloads(turn, "guardrail_decision", GuardrailDecisionEvent)
    assert any(
        e.decision.violation_type == "PROMPT_INJECTION" and not e.decision.allowed
        for e in decisions
    )
    assert client.get("/api/debug/snapshot").json() == run.snapshot
