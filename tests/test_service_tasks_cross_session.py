"""Four-stage service tasks survive a closed chat and resume from the latest order version."""

from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session
from test_after_sales_e2e import RETURN, case_model, conversation

from shoppilot.api.app import create_app
from shoppilot.config import Settings
from shoppilot.contracts.fsm import ChatResponse
from shoppilot.contracts.handoff import SessionOwnershipDTO
from shoppilot.db.models import AfterSales, Order, ServiceTask, SupportSession
from shoppilot.guardrails.audit import list_guardrail_audits
from shoppilot.llm.fake import RoutedFakeChatModel, ScriptedFakeChatModel, ScriptedStep, ScriptRoute
from shoppilot.llm.provider import AssistantReply, ChatModelProtocol, Messages

SEED = {"seed_file": "demo_base.yaml"}


class RecordingPlanner(ScriptedFakeChatModel):
    def __init__(self, steps: list[ScriptedStep]) -> None:
        super().__init__(steps)
        self.prompts: list[str] = []

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        self.prompts.append(str(messages))
        return super().invoke(messages, response_schema=response_schema)


@pytest.fixture
def config(tmp_db_url: str, tmp_path: Path) -> Settings:
    return Settings(env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "tasks.db")


def _chat(web: TestClient, message: str, session_id: str, **extra: object) -> ChatResponse:
    response = web.post(
        "/api/chat",
        json={"user_id": "buyer", "session_id": session_id, "message": message, **extra},
    )
    response.raise_for_status()
    return ChatResponse.model_validate(response.json())


def test_closed_return_resumes_from_the_latest_order_version(
    db_session: Session, config: Settings
) -> None:
    with TestClient(create_app(config, case_model(conversation(RETURN), 2))) as web:
        assert web.post("/api/debug/reset-seed", json=SEED).is_success
        assert _chat(web, "申请退货", "s1").fsm_state == "AWAITING_USER_CONFIRM"
        settled = _chat(web, "确认", "s1")
        assert settled.fsm_state == "SETTLED" and settled.entity_id
        db_session.rollback()
        foreign = web.post("/api/chat/s1/close", json={"user_id": "member"})
        assert foreign.status_code == 404 and "recent-delivery" not in foreign.text
        session_row = db_session.get(SupportSession, "s1")
        assert session_row is not None and session_row.ownership_state == "AI_ACTIVE"
        session_row.ownership_state = "PENDING_HANDOFF"
        db_session.commit()
        waiting = web.post("/api/chat/s1/close", json={"user_id": "buyer"})
        assert waiting.status_code == 409 and "坐席" in waiting.json()["message"]
        session_row.ownership_state = "HUMAN_OWNED"
        db_session.commit()
        owned = web.post("/api/chat/s1/close", json={"user_id": "buyer"})
        assert owned.status_code == 409
        session_row.ownership_state = "AI_ACTIVE"
        db_session.commit()
        closed = web.post("/api/chat/s1/close", json={"user_id": "buyer"})
        assert closed.status_code == 200
        ownership = SessionOwnershipDTO.model_validate(closed.json())
        assert ownership.ownership_state == "RESOLVED"
        again = web.post("/api/chat/s1/close", json={"user_id": "buyer"})
        assert again.status_code == 409
        blocked = web.post(
            "/api/chat", json={"user_id": "buyer", "session_id": "s1", "message": "进度如何"}
        )
        assert blocked.status_code == 409 and "新会话" in blocked.json()["message"]
    db_session.rollback()
    task = db_session.scalars(
        select(ServiceTask).where(ServiceTask.order_id == "recent-delivery")
    ).one()
    assert task.conversation_state == "CLOSED"
    assert (task.application_state, task.fulfillment_state, task.settlement_state) == (
        "APPLIED",
        "RETURNING",
        "PENDING",
    )
    assert task.after_sales_id == settled.entity_id
    order = db_session.get(Order, "recent-delivery")
    case = db_session.get(AfterSales, settled.entity_id)
    assert order is not None and case is not None
    order.version = 5
    case.status = "RECEIVED"
    db_session.commit()

    planner = RecordingPlanner(
        [
            ScriptedStep(
                structured={
                    "action": "dispatch",
                    "subtasks": [{"subtask_id": "shopping", "domain": "sales", "goal": "选购耳机"}],
                }
            ),
            ScriptedStep(
                structured={
                    "action": "dispatch",
                    "subtasks": [
                        {
                            "subtask_id": task.task_id,
                            "domain": "after_sales",
                            "goal": "核对售后进度",
                        }
                    ],
                }
            ),
        ]
    )
    intake = ScriptedStep(structured={"intent": "RETURN_REFUND", "reason_code": "DAMAGED"})
    workers = RoutedFakeChatModel(
        {
            "sales": [ScriptedStep(structured={"action": "clarify", "preferences": "耳机"})],
            "after_sales": [intake, *conversation(RETURN)[1:3]],
        }
    )

    def model(route: ScriptRoute) -> ChatModelProtocol:
        return planner if route == "planner" else workers.for_role(route)

    with TestClient(create_app(config, model)) as web:
        opened = _chat(web, "想买耳机", "s2", entry_context={"entry_type": "platform"})
        assert opened.pending_service_tasks and len(opened.pending_service_tasks) == 1
        projected = opened.pending_service_tasks[0]
        assert projected.task_id == task.task_id
        assert projected.order_version_snapshot == 5
        assert projected.fulfillment_state == "RECEIVED"
        prompt = planner.prompts[0]
        assert "recent-delivery" in prompt and "pending_service_tasks" in prompt
        assert "delayed-parcel" not in prompt and "user_id" not in prompt
        resumed = _chat(
            web,
            "帮我核对进度",
            "s2",
            entry_context={"entry_type": "shop", "shop_id": "audio"},
            resume_service_task_id=task.task_id,
        )
        assert resumed.subtasks and resumed.subtasks[0].subtask_id == task.task_id
        facts = resumed.subtasks[0].structured_facts
        assert (facts["order_id"], facts["item_id"], facts["order_version"]) == (
            "recent-delivery",
            "recent-headset",
            5,
        )
        assert resumed.task_stack and resumed.task_stack[0].frame_id == "shopping"
        assert resumed.task_stack[0].status == "suspended"
        graph = cast(FastAPI, web.app).state.chat_service.supervisor.graph
        saved = graph.get_state({"configurable": {"thread_id": "s2"}}).values
        slot = saved["subtask_slots"][task.task_id]["domain_state"]
        assert slot["service_task_id"] == task.task_id
        assert slot["active_binding"]["order_version"] == 5
        stolen = web.post(
            "/api/chat",
            json={
                "user_id": "member",
                "session_id": "stolen",
                "message": "继续办昨天的退货",
                "resume_service_task_id": task.task_id,
            },
        )
        assert stolen.status_code == 404
        assert "recent-delivery" not in stolen.text and task.task_id not in stolen.text
        app = cast(FastAPI, web.app)
        checkpoint = app.state.chat_service.supervisor.graph.get_state(
            cast(RunnableConfig, {"configurable": {"thread_id": "stolen"}})
        )
        assert not checkpoint.values and not checkpoint.next
    db_session.rollback()
    db_session.expire_all()
    audits = list_guardrail_audits(db_session, session_id="stolen")
    assert any(record.violation_type == "IDOR" for record in audits)
    stored = db_session.get(ServiceTask, task.task_id)
    assert stored is not None and stored.order_version_snapshot == 5
    assert db_session.get(SupportSession, "stolen") is None
