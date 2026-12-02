"""End-to-end handoff, four-stage tasks and business-event wakeup over HTTP."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, JsonValue
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from test_after_sales_e2e import Claim, case_model, conversation

from shoppilot.agents.aggregator import ModelFor
from shoppilot.api.app import create_app
from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.events import BusinessEventRequest, BusinessEventResult
from shoppilot.contracts.fsm import ChatResponse
from shoppilot.contracts.handoff import DeskQueueItem, HandoffPackage
from shoppilot.db.models import (
    AfterSales,
    HandoffPackageRecord,
    HumanDecisionAudit,
    Order,
    OrderItem,
    ServiceTask,
    SessionMessage,
    Shipment,
    SupportSession,
    TaskNotification,
)
from shoppilot.llm import ChatModelProtocol, ToolCallProposal
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep, ScriptRoute
from shoppilot.llm.provider import AssistantReply, Messages

ANCHOR = datetime(2026, 1, 15, 12, tzinfo=UTC)
SEED = {"seed_file": "handoff_lifecycle_cases.yaml"}
DISPATCH: dict[str, JsonValue] = {
    "action": "dispatch",
    "subtasks": [{"subtask_id": "after_sales", "domain": "after_sales", "goal": "办理退货退款"}],
}


class _RecordingPlanner(ScriptedFakeChatModel):
    def __init__(self, steps: list[ScriptedStep]) -> None:
        super().__init__(steps)
        self.prompts: list[str] = []

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        self.prompts.append(str(messages))
        return super().invoke(messages, response_schema=response_schema)


class _Reply(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def text(self) -> str: ...

    def json(self) -> dict[str, object]: ...


@pytest.fixture
def config(tmp_db_url: str, tmp_path: Path) -> Settings:
    return Settings(env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "handoff-e2e.db")


def test_human_owned_nudges_do_not_reach_the_model(db_session: Session, config: Settings) -> None:
    planner = _RecordingPlanner([])
    with _client(config, _routes(planner, _suggestions(1))) as web:
        _seed(web)
        suspended = _chat(web, "你们是骗子", "owned-case")
        assert suspended.ownership_state == "PENDING_HANDOFF"
        assert _claim(web, _version(web, "owned-case"), session_id="owned-case").status_code == 200
        before = len(planner.prompts)
        for text in ("还没好吗", "请快一点", "我还在等"):
            nudge = _chat(web, text, "owned-case")
            assert nudge.ownership_state == "HUMAN_OWNED" and "记下" in nudge.reply
        assert len(planner.prompts) == before
    db_session.rollback()
    db_session.expire_all()
    stored = db_session.scalars(
        select(SessionMessage).where(SessionMessage.session_id == "owned-case")
    ).all()
    nudges = [row for row in stored if row.content in {"还没好吗", "请快一点", "我还在等"}]
    assert len(nudges) == 3 and {row.sender for row in nudges} == {"buyer"}
    echoed = {row.content for row in nudges}
    assert not any(row.sender == "ai_agent" and row.content in echoed for row in stored)


def test_over_limit_approval_persists_the_refund_and_the_agent(
    db_session: Session, config: Settings
) -> None:
    planner = _RecordingPlanner([ScriptedStep(structured=DISPATCH)])
    with _client(config, _routes(planner, _suggestions(1), specialist=_camera_steps())) as web:
        _seed(web)
        suspended = _chat(web, "这台相机要退货退款", "limit-case")
        assert suspended.ownership_state == "PENDING_HANDOFF" and suspended.handoff_id
        package = _entry(web, "limit-case").handoff
        assert package is not None and _package_is_complete(package)
        assert _claim(web, _version(web, "limit-case"), session_id="limit-case").status_code == 200
        approved = _decide(web, "limit-case", "approve", approved_refund_cents=35000)
        assert approved.status_code == 200
    db_session.rollback()
    db_session.expire_all()
    saved = db_session.scalars(
        select(AfterSales).where(AfterSales.order_id == "limit-camera")
    ).one()
    assert saved.refund_cents == 35000 and saved.status == "APPLIED"
    audit = db_session.scalars(
        select(HumanDecisionAudit).where(HumanDecisionAudit.session_id == "limit-case")
    ).one()
    assert audit.human_agent_id == "agent-1" and audit.decision == "approve"
    assert audit.approved_refund_cents == 35000 and audit.reason == "同意退款"


def test_only_one_agent_claims_the_same_pending_session(
    db_session: Session, config: Settings
) -> None:
    del db_session
    with _client(config, _routes(_RecordingPlanner([]), _suggestions(1))) as web:
        _seed(web)
        _chat(web, "我要起诉", "race-case")
        version = _version(web, "race-case")
        with ThreadPoolExecutor(max_workers=2) as pool:
            raced = list(
                pool.map(
                    lambda agent: _claim(web, version, agent=agent, session_id="race-case"),
                    ("agent-1", "agent-2"),
                )
            )
        assert sorted(response.status_code for response in raced) == [200, 409]
        conflict = next(response for response in raced if response.status_code == 409)
        assert conflict.json()["error_code"] == "VERSION_CONFLICT"


def test_closed_return_resumes_from_a_different_entry(
    db_session: Session, config: Settings
) -> None:
    claim = Claim("RETURN_REFUND", "plain-buds", "plain-line", goods=12900)
    with _client(config, case_model(conversation(claim), 2)) as web:
        _seed(web)
        _deliver_plain_order(db_session)
        opened = _chat(web, "申请退货", "return-chat")
        assert opened.fsm_state == "AWAITING_USER_CONFIRM"
        assert opened.ownership_state != "PENDING_HANDOFF"
        settled = _chat(web, "确认", "return-chat")
        assert settled.fsm_state == "SETTLED" and settled.entity_id
        closed = web.post("/api/chat/return-chat/close", json={"user_id": "buyer"})
        assert closed.status_code == 200 and closed.json()["ownership_state"] == "RESOLVED"
    db_session.rollback()
    db_session.expire_all()
    task = db_session.scalars(select(ServiceTask).where(ServiceTask.order_id == "plain-buds")).one()
    assert task.conversation_state == "CLOSED"
    assert (task.application_state, task.fulfillment_state, task.settlement_state) == (
        "APPLIED",
        "RETURNING",
        "PENDING",
    )
    order = db_session.get(Order, "plain-buds")
    case = db_session.get(AfterSales, settled.entity_id)
    assert order is not None and case is not None and case.refund_cents == 12900
    order.version = 5
    case.status = "RECEIVED"
    db_session.commit()
    planner = _RecordingPlanner([_clarify("请选择要继续的事项。")])
    with _client(config, _routes(planner, _suggestions(1))) as web:
        resumed = web.post(
            "/api/chat",
            json={
                "user_id": "buyer",
                "session_id": "next-day",
                "message": "继续办理",
                "entry_context": {"entry_type": "shop", "shop_id": "audio"},
                "resume_service_task_id": task.task_id,
            },
        )
        assert resumed.status_code == 200
        chat = ChatResponse.model_validate(resumed.json())
        assert chat.task_stack and chat.task_stack[0].binding.order_version == 5
        assert chat.task_stack[0].binding.order_id == "plain-buds"
        assert "plain-buds" in planner.prompts[0] and "user_id" not in planner.prompts[0]


def test_events_stay_idempotent_and_a_desk_session_is_not_answered(
    db_session: Session, config: Settings
) -> None:
    planner = _RecordingPlanner([_clarify("请说明要继续办理的内容。")] * 2)
    with _client(config, _routes(planner, _suggestions(1))) as web:
        _seed(web)
        signed = _post(
            web, _event("evt-signed", "RETURN_PARCEL_SIGNED", after_sales_id="returning-buds")
        )
        assert signed.status_code == 200
        replay = _post(
            web, _event("evt-signed", "RETURN_PARCEL_SIGNED", after_sales_id="returning-buds")
        )
        assert replay.status_code == 200
        assert BusinessEventResult.model_validate(replay.json()).replayed
        credited = _post(
            web,
            _event(
                "evt-credited",
                "REFUND_CREDITED",
                after_sales_id="returning-buds",
                refund_cents=12900,
            ),
        )
        assert credited.status_code == 200
        published = BusinessEventResult.model_validate(credited.json())
        assert published.notification is not None
        note_id = published.notification.notification_id
        conflict = _post(
            web,
            _event(
                "evt-credited",
                "REFUND_CREDITED",
                after_sales_id="returning-buds",
                refund_cents=12900,
                detail="改写",
            ),
        )
        assert conflict.status_code == 409
        assert conflict.json()["error_code"] == "IDEMPOTENCY_CONFLICT"
        opened = web.post(
            "/api/chat",
            json={
                "user_id": "buyer",
                "session_id": "wake-chat",
                "message": "退款到了吗",
                "wakeup_notification_id": note_id,
            },
        )
        assert opened.status_code == 200
        chat = ChatResponse.model_validate(opened.json())
        assert chat.pending_service_tasks and "129.00" in chat.pending_service_tasks[0].summary
        assert "129.00" in planner.prompts[0] and "user_id" not in planner.prompts[0]
        calls = len(planner.prompts)
        _chat(web, "你们是骗子", "desk-case")
        assert _claim(web, _version(web, "desk-case"), session_id="desk-case").status_code == 200
        delayed = _post(
            web,
            _event(
                "evt-delay",
                "LOGISTICS_EXCEPTION",
                order_id="transit-cable",
                tracking_no="transit-track",
                anomaly="delayed",
            ),
        )
        assert delayed.status_code == 200 and len(planner.prompts) == calls
        buyers = web.get("/api/events/notifications/buyer")
        assert buyers.status_code == 200
        assert all("延误" not in str(item) for item in buyers.json())
        desk = _entry(web, "desk-case")
        assert desk.unread_notifications and desk.unread_notifications[0].audience == "human_desk"
    db_session.rollback()
    db_session.expire_all()
    item = db_session.get(OrderItem, "return-line")
    shipment = db_session.get(Shipment, "transit-track")
    assert item is not None and item.refunded_cents == 12900
    assert shipment is not None and shipment.anomaly == "delayed"
    notes = db_session.scalars(
        select(TaskNotification).where(TaskNotification.event_id == "evt-signed")
    ).all()
    assert len(notes) == 1


def test_sentiment_and_repeated_failure_escalate_but_a_routine_return_does_not(
    db_session: Session, config: Settings
) -> None:
    planner = _RecordingPlanner([_clarify("请再说明一次。")] * 4)
    with _client(config, _routes(planner, _suggestions(2))) as web:
        _seed(web)
        first = _chat(web, "服务太差劲", "appease-case")
        assert first.ownership_state != "PENDING_HANDOFF"
        second = _chat(web, "真的气死了", "appease-case")
        assert second.ownership_state == "PENDING_HANDOFF"
        _chat(web, "没听懂", "repeat-case")
        blocked = _chat(web, "还是没听懂", "repeat-case")
        assert blocked.ownership_state == "PENDING_HANDOFF"
        routine = _chat(web, "我要退货", "routine-case")
        assert routine.ownership_state != "PENDING_HANDOFF"
    db_session.rollback()
    db_session.expire_all()
    appease = db_session.get(SupportSession, "appease-case")
    repeated = db_session.get(SupportSession, "repeat-case")
    routine_row = db_session.get(SupportSession, "routine-case")
    assert appease is not None and appease.handoff_reason_code == "NEGATIVE_SENTIMENT"
    assert appease.sentiment_escalation_turns >= 1
    assert repeated is not None and repeated.handoff_reason_code == "REPEATED_FAILURE"
    assert repeated.consecutive_clarify_count == 2
    assert routine_row is not None and routine_row.ownership_state == "AI_ACTIVE"
    assert routine_row.handoff_reason_code is None and routine_row.consecutive_clarify_count == 1
    packages = db_session.scalars(
        select(HandoffPackageRecord).where(HandoffPackageRecord.session_id == "routine-case")
    ).all()
    assert packages == []


def test_return_to_ai_lets_the_buyer_continue(db_session: Session, config: Settings) -> None:
    del db_session
    planner = _RecordingPlanner([_clarify("请再说明。")] * 2 + [_clarify("推荐同店黑色耳机。")])
    with _client(config, _routes(planner, _suggestions(1))) as web:
        _seed(web)
        _chat(web, "请帮我看一下", "resume-ai")
        assert _chat(web, "再查查", "resume-ai").ownership_state == "PENDING_HANDOFF"
        assert _claim(web, _version(web, "resume-ai"), session_id="resume-ai").status_code == 200
        returned = _decide(web, "resume-ai", "return_to_ai")
        assert returned.status_code == 200 and returned.json()["ownership_state"] == "AI_ACTIVE"
        continued = _chat(web, "推荐一款耳机", "resume-ai")
        assert continued.ownership_state == "AI_ACTIVE"
        assert continued.handoff_id is None
        assert "黑色耳机" in continued.reply and "记下" not in continued.reply
        assert planner.prompts


def test_rejected_decision_writes_no_refund_and_tells_the_buyer(
    db_session: Session, config: Settings
) -> None:
    with _client(config, _routes(_RecordingPlanner([]), _suggestions(1))) as web:
        _seed(web)
        before = _after_sales_count(db_session)
        _chat(web, "我要曝光", "reject-case")
        claimed = _claim(web, _version(web, "reject-case"), session_id="reject-case")
        assert claimed.status_code == 200
        rejected = _decide(web, "reject-case", "reject", reason="不符合退货条件")
        assert rejected.status_code == 200
        assert rejected.json()["reply"] == "不符合退货条件"
        assert rejected.json()["ownership_state"] == "HUMAN_OWNED"
        released = _decide(web, "reject-case", "return_to_ai", reason="交回客服")
        assert released.status_code == 200 and released.json()["ownership_state"] == "AI_ACTIVE"
    db_session.rollback()
    db_session.expire_all()
    assert _after_sales_count(db_session) == before
    camera = db_session.get(Order, "limit-camera")
    assert camera is not None and camera.version == 1
    audit = db_session.scalars(
        select(HumanDecisionAudit).where(
            HumanDecisionAudit.session_id == "reject-case", HumanDecisionAudit.decision == "reject"
        )
    ).one()
    assert audit.decision == "reject" and audit.human_agent_id == "agent-1"
    assert audit.approved_refund_cents is None
    told = db_session.scalars(
        select(SessionMessage).where(SessionMessage.session_id == "reject-case")
    ).all()
    assert any(
        row.sender == "human_agent"
        and row.sender_id == "agent-1"
        and row.content == "不符合退货条件"
        for row in told
    )


def _client(config: Settings, model: ModelFor) -> TestClient:
    return TestClient(create_app(config, model, clock=lambda: ANCHOR))


def _seed(web: TestClient) -> None:
    assert web.post("/api/debug/reset-seed", json=SEED).is_success


def _clarify(question: str) -> ScriptedStep:
    return ScriptedStep(structured={"action": "clarify", "clarification_question": question})


def _suggestions(count: int) -> ScriptedFakeChatModel:
    step = ScriptedStep(structured={"suggested_actions": ["先核对订单事实。"]})
    return ScriptedFakeChatModel([step] * count)


def _routes(
    planner: ScriptedFakeChatModel,
    handoff: ScriptedFakeChatModel,
    specialist: ScriptedFakeChatModel | None = None,
) -> ModelFor:
    def model(route: ScriptRoute) -> ChatModelProtocol:
        if route == "planner":
            return planner
        if route == "handoff":
            return handoff
        if route == ("after_sales", "after_sales") and specialist is not None:
            return specialist
        raise ShopPilotDomainError(ErrorCode.LLM_UNAVAILABLE, "No script for this route.")

    return model


def _camera_steps() -> ScriptedFakeChatModel:
    return ScriptedFakeChatModel(
        [
            ScriptedStep(
                structured={
                    "intent": "RETURN_REFUND",
                    "order_id": "limit-camera",
                    "item_id": "camera-line",
                    "reason_code": "DAMAGED",
                    "reason": "相机有货损",
                }
            ),
            ScriptedStep(
                tool_calls=(
                    ToolCallProposal(
                        name="get_order_detail", id="order", args={"order_id": "limit-camera"}
                    ),
                )
            ),
            ScriptedStep(
                tool_calls=(
                    ToolCallProposal(
                        name="check_after_sales_eligibility",
                        id="eligibility",
                        args={
                            "order_id": "limit-camera",
                            "action_type": "RETURN_REFUND",
                            "item_id": "camera-line",
                            "reason_code": "DAMAGED",
                        },
                    ),
                )
            ),
        ]
    )


def _chat(web: TestClient, message: str, session_id: str) -> ChatResponse:
    response = web.post(
        "/api/chat?debug_fsm=true",
        json={"user_id": "buyer", "session_id": session_id, "message": message},
    )
    response.raise_for_status()
    return ChatResponse.model_validate(response.json())


def _post(web: TestClient, event: BusinessEventRequest) -> _Reply:
    return web.post("/api/events/business", json=event.model_dump(mode="json"))


def _event(event_id: str, event_type: str, **extra: object) -> BusinessEventRequest:
    return BusinessEventRequest.model_validate(
        {"event_id": event_id, "event_type": event_type, "occurred_at": ANCHOR, **extra}
    )


def _entry(web: TestClient, session_id: str) -> DeskQueueItem:
    response = web.get("/api/desk/queue")
    response.raise_for_status()
    return next(
        DeskQueueItem.model_validate(item)
        for item in response.json()
        if item["session_id"] == session_id
    )


def _version(web: TestClient, session_id: str) -> int:
    return _entry(web, session_id).ownership_version


def _claim(web: TestClient, version: int, agent: str = "agent-1", session_id: str = "") -> _Reply:
    return web.post(
        f"/api/desk/{session_id}/claim",
        json={"human_agent_id": agent, "expected_version": version},
    )


def _decide(
    web: TestClient,
    session_id: str,
    decision: str,
    *,
    approved_refund_cents: int | None = None,
    reason: str | None = None,
) -> _Reply:
    body: dict[str, object] = {
        "human_agent_id": "agent-1",
        "decision": decision,
        "reason": reason or ("同意退款" if decision == "approve" else "转回处理"),
    }
    if approved_refund_cents is not None:
        body["approved_refund_cents"] = approved_refund_cents
    return web.post(f"/api/desk/{session_id}/decide", json=body)


def _package_is_complete(package: HandoffPackage) -> bool:
    decision = package.pending_decision
    quote = decision.get("reference_quote") if isinstance(decision, dict) else None
    maximum = quote.get("max_refundable_cents") if isinstance(quote, dict) else None
    return (
        package.reason_code == "AMOUNT_EXCEEDED"
        and bool(package.customer_summary)
        and bool(package.order_snapshots)
        and "REFUND_ABOVE_LIMIT" in package.policy_hits
        and maximum == 35000
        and bool(package.suggested_actions)
    )


def _deliver_plain_order(db_session: Session) -> None:
    db_session.add(
        Order(
            order_id="plain-buds",
            user_id="buyer",
            shop_id="audio",
            paid_cents=12900,
            shipping_cents=0,
            shipping_address="演练地址甲",
            status="DELIVERED",
            version=1,
            paid_at=ANCHOR,
            shipped_at=ANCHOR,
            delivered_at=ANCHOR,
        )
    )
    db_session.add(
        OrderItem(
            item_id="plain-line",
            order_id="plain-buds",
            sku_id="buds-black",
            qty=1,
            unit_price_cents=12900,
            paid_cents=12900,
        )
    )
    db_session.commit()


def _after_sales_count(db_session: Session) -> int:
    db_session.rollback()
    counted = db_session.scalar(select(func.count()).select_from(AfterSales))
    return int(counted or 0)
