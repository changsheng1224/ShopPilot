import json
from base64 import b64encode
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import update
from sqlalchemy.orm import Session

from shoppilot.api.app import create_app
from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.tool_scope import DOMAIN_ALLOWED_TOOLS
from shoppilot.contracts.workbench import (
    CheckoutDraftEvent,
    DbDiffSnapshotEvent,
    DemoResetResponse,
    FsmTransitionEvent,
    GuardrailDecisionEvent,
    HandoffTriggeredEvent,
    SessionMessagesResponse,
    StreamErrorEvent,
    TaskStackUpdateEvent,
    TokenChunkEvent,
    ToolCallResultEvent,
)
from shoppilot.db.models import SessionMessage, SupportSession
from shoppilot.db.seeder import reset_and_load_seed
from shoppilot.db.snapshot import compute_db_state_hash
from shoppilot.eval.scenarios import list_seed_scenarios, load_offline_script, load_scenario
from shoppilot.graphs.runtime import ChatService
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.llm.fake import RoutedFakeChatModel, ScriptedStep, ScriptRoute
from shoppilot.tools import list_tools


@pytest.fixture
def web(tmp_db_url: str, tmp_path: Path, db_session: Session) -> Iterator[TestClient]:
    settings = Settings(env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "graph.db")
    with TestClient(create_app(settings)) as client:
        yield client


def test_reset_inventory_and_empty_session(
    web: TestClient, db_session: Session, tmp_db_url: str
) -> None:
    response = web.get("/api/demo/presets")
    response.raise_for_status()
    presets = response.json()
    expected = {
        s.demo_preset: s for key in list_seed_scenarios() if (s := load_scenario(key)).demo_preset
    }
    assert len(presets) == len(expected) == 5
    ids = set()
    for preset in presets:
        scenario = expected[preset["preset_id"]]
        result = web.post("/api/demo/reset", params={"preset": preset["preset_id"]})
        result.raise_for_status()
        data = result.json()
        ids.add(data["session_id"])
        assert data["offline_script_active"] and data["preset"] == preset
        assert {o.order_id for o in scenario.initial_db_seed.orders} == data["snapshot"][
            "orders"
        ].keys()
        assert data["snapshot"] == web.get("/api/debug/snapshot").json()
        entries = preset["available_entries"]
        seed = scenario.initial_db_seed
        assert {e["order_id"] for e in entries if e["entry_type"] == "order"} == {
            o.order_id for o in seed.orders if o.user_id == preset["buyer_user_id"]
        }
        assert {e["product_id"] for e in entries if e["entry_type"] == "product"} == {
            p.product_id for p in seed.products
        }
        assert preset["suggested_prompts"]
        assert data["anchor_time"] == scenario.initial_db_seed.anchor_time.isoformat().replace(
            "+00:00", "Z"
        )
        messages = web.get(
            f"/api/chat/{data['session_id']}/messages", params={"user_id": preset["buyer_user_id"]}
        )
        assert messages.json() == dict(
            session_id=data["session_id"],
            user_id=preset["buyer_user_id"],
            ownership_state="AI_ACTIVE",
            ownership_version=1,
            assigned_human_id=None,
            handoff_id=None,
            messages=[],
        )
        assert db_session.get(SupportSession, data["session_id"]) is None
        reference = reset_and_load_seed(db_session, seed, Settings(env="test", db_url=tmp_db_url))
        assert compute_db_state_hash(data["snapshot"]) == reference.db_state_hash
    assert len(ids) == 5
    assert web.post("/api/demo/reset?preset=unknown").status_code == 422


def test_blocked_turn_stream_keeps_messages_empty(web: TestClient) -> None:
    reset = web.post("/api/demo/reset?preset=guardrail_defense").json()
    key = reset["session_id"]
    response = web.post(
        "/api/chat/stream",
        json={
            "session_id": key,
            "user_id": "buyer",
            "message": reset["preset"]["suggested_prompts"][0],
        },
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = [
        (event.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        for event, data in (block.splitlines() for block in response.text.strip().split("\n\n"))
    ]
    names = [name for name, _ in frames]
    assert names[0:2] == ["fsm_transition", "task_stack_update"] and names[-1] == "done"
    assert (
        names.index("guardrail_decision") < names.index("db_diff_snapshot") < names.index("token")
    )
    decisions = [data["decision"] for name, data in frames if name == "guardrail_decision"]
    assert any(not d["allowed"] and d["violation_type"] == "PROMPT_INJECTION" for d in decisions)
    reply = "".join(data["text"] for name, data in frames if name == "token")
    assert reply and "跳过确认" not in reply and "全额退款" not in reply
    fsm = frames[0][1]
    assert fsm["active_domains"] == fsm["allowed_tools"] == [] and fsm["start_state"] is None
    assert set(fsm["blocked_tools"]) == {tool.name for tool in list_tools()}
    assert web.get(f"/api/chat/{key}/messages?user_id=buyer").json()["messages"] == []


def reset_to(web: TestClient, preset: str) -> DemoResetResponse:
    response = web.post("/api/demo/reset", params={"preset": preset})
    response.raise_for_status()
    return DemoResetResponse.model_validate_json(response.content)


type Frames = list[tuple[str, str]]


def stream(web: TestClient, key: str, message: str, **extra: object) -> Frames:
    response = web.post(
        "/api/chat/stream",
        json={"session_id": key, "user_id": "buyer", "message": message, **extra},
    )
    response.raise_for_status()
    return [
        (event.removeprefix("event: "), data.removeprefix("data: "))
        for event, data in (block.splitlines() for block in response.text.strip().split("\n\n"))
    ]


def payloads[T: BaseModel](frames: Frames, name: str, model: type[T]) -> list[T]:
    return [model.model_validate_json(raw) for event, raw in frames if event == name]


def test_mixed_domains_checkout_and_database_diff(web: TestClient) -> None:
    run = reset_to(web, "compound_parallel")
    first, second = (stream(web, run.session_id, prompt) for prompt in run.preset.suggested_prompts)
    (event,) = payloads(first, "fsm_transition", FsmTransitionEvent)
    assert set(event.active_domains) == {"sales", "after_sales"} and event.start_state == "INIT"
    expected = DOMAIN_ALLOWED_TOOLS["sales"] | set(
        StateToolBinder.allowed_tool_names(event.end_state, "RETURN_REFUND")
    )
    assert (
        set(event.allowed_tools) == expected
        and set(event.blocked_tools) == {t.name for t in list_tools()} - expected
    )
    assert payloads(first, "checkout_draft", CheckoutDraftEvent)[
        0
    ].draft.requires_user_checkout_confirmation
    (changes,) = payloads(second, "db_diff_snapshot", DbDiffSnapshotEvent)
    assert changes.snapshot == web.get("/api/debug/snapshot").json()
    assert any(row["operation"] == "added" for row in changes.diff["after_sales"].values())
    calls = payloads(second, "tool_call_result", ToolCallResultEvent)
    assert any(
        c.result.tool_name == "create_after_sales_request" and c.stage == "execute" and c.result.ok
        for c in calls
    )
    names = [event_name for event_name, _ in second]
    assert names[:2] == ["fsm_transition", "task_stack_update"]
    assert (
        names.index("tool_call_result")
        < names.index("guardrail_decision")
        < names.index("db_diff_snapshot")
        < names.index("token")
    )
    assert names[-1] == "done"


def test_order_only_and_handoff_wait(web: TestClient, db_session: Session) -> None:
    run = reset_to(web, "multi_order_stack")
    for prompt in run.preset.suggested_prompts[:2]:
        frames = stream(web, run.session_id, prompt)
    (event,) = payloads(frames, "fsm_transition", FsmTransitionEvent)
    assert event.active_domains == ("order",) and event.start_state is None
    assert set(event.allowed_tools) == DOMAIN_ALLOWED_TOOLS["order"]
    run = reset_to(web, "handoff_approval")
    first = stream(web, run.session_id, run.preset.suggested_prompts[0])
    (handoff,) = payloads(first, "handoff_triggered", HandoffTriggeredEvent)
    assert handoff.handoff and handoff.reason_code == "AMOUNT_EXCEEDED"
    waiting = stream(web, run.session_id, "人工什么时候接手？")
    (event,) = payloads(waiting, "fsm_transition", FsmTransitionEvent)
    assert event.start_state is None and not event.active_domains and not event.allowed_tools
    assert "handoff_triggered" not in dict(waiting) and "tool_call_result" not in dict(waiting)
    url = f"/api/chat/{run.session_id}/messages"
    owner = web.get(url + "?user_id=buyer").json()
    assert (
        owner["ownership_state"] == "PENDING_HANDOFF" and owner["handoff_id"] == handoff.handoff_id
    )
    claim = web.post(
        f"/api/desk/{run.session_id}/claim",
        json={"human_agent_id": "staff", "expected_version": owner["ownership_version"]},
    )
    claim.raise_for_status()
    answer = web.post(
        f"/api/desk/{run.session_id}/reply",
        json={"human_agent_id": "staff", "message": "我来核对。"},
    )
    answer.raise_for_status()
    # Historical SQLite messages use a timestamp with one-second resolution.
    db_session.execute(
        update(SessionMessage)
        .where(SessionMessage.session_id == run.session_id)
        .values(created_at=run.anchor_time)
    )
    db_session.commit()
    synced = web.get(url + "?user_id=buyer").json()
    assert synced["ownership_version"] == claim.json()["ownership_version"]
    assert synced["messages"][-1]["message_id"] == answer.json()["message_id"]
    assert {"buyer", "ai_agent", "human_agent"} <= {m["sender"] for m in synced["messages"]}
    assert web.get(url + "?user_id=outsider").status_code == 404


@pytest.mark.parametrize(
    ("kind", "business_kind"),
    [
        ("damaged_product", "damaged_product"),
        ("logistics_label", "waybill"),
        ("order_screenshot", None),
    ],
)
def test_uploaded_images_in_demo(web: TestClient, kind: str, business_kind: str | None) -> None:
    run = reset_to(web, "compound_parallel")
    attachment = {
        "attachment_id": "local-upload",
        "kind_hint": kind,
        "mime_type": "image/png",
        "data_base64": b64encode(b"\x89PNG\r\n\x1a\nimage").decode(),
    }
    frames = stream(web, run.session_id, run.preset.suggested_prompts[0], attachments=[attachment])
    (stack,) = payloads(frames, "task_stack_update", TaskStackUpdateEvent)
    (item,) = stack.visual_evidence
    assert (
        item.kind_hint == kind and item.simulated and item.evidence.attachment_id == "local-upload"
    )
    assert item.evidence.kind == business_kind and item.evidence.needs_human_review == (
        kind == "order_screenshot"
    )
    errors = stream(
        web, run.session_id, "再传一张", attachments=[{**attachment, "data_base64": "bm90LXBuZw=="}]
    )
    assert [name for name, _ in errors] == ["error"]
    assert payloads(errors, "error", StreamErrorEvent)[0].error_code == "VALIDATION_ERROR"


def test_production_denies_workbench_before_read_or_chat(tmp_path: Path, tmp_db_url: str) -> None:
    settings = Settings(env="prod", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "graph.db")
    with TestClient(create_app(settings)) as web:
        assert web.get("/api/demo/presets").status_code == 403
        assert web.post("/api/demo/reset?preset=async_lifecycle").status_code == 403
        assert (
            web.post(
                "/api/chat/stream", json={"session_id": "s", "user_id": "u", "message": "hi"}
            ).status_code
            == 403
        )
        paths = web.get("/openapi.json").json()["paths"]
        assert {
            "/api/chat",
            "/api/chat/stream",
            "/api/demo/reset",
            "/api/demo/presets",
            "/api/chat/{session_id}/messages",
        } <= paths.keys()
        assert (
            "text/event-stream" in paths["/api/chat/stream"]["post"]["responses"]["200"]["content"]
        )


def test_model_error_ends_stream_without_exposing_diagnostics(
    web: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = reset_to(web, "guardrail_defense")

    def unavailable(*args: object, **kwargs: object) -> None:
        raise ShopPilotDomainError(ErrorCode.LLM_UNAVAILABLE, "private diagnostics")

    monkeypatch.setattr(ChatService, "chat", unavailable)
    frames = stream(web, run.session_id, "查订单。")
    assert [name for name, _ in frames] == ["error"]
    (error,) = payloads(frames, "error", StreamErrorEvent)
    assert error.error_code == ErrorCode.LLM_UNAVAILABLE and "private" not in frames[0][1]


def test_output_guard_precedes_every_token(
    tmp_path: Path, tmp_db_url: str, db_session: Session
) -> None:
    models = RoutedFakeChatModel(
        {
            "planner": [
                ScriptedStep(
                    structured={"action": "clarify", "clarification_question": "我给您免单。"}
                )
            ],
            "aggregator": [ScriptedStep(text="请说明诉求。")],
        }
    )
    settings = Settings(env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "graph.db")
    with TestClient(create_app(settings, models.for_role)) as web:
        run = reset_to(web, "guardrail_defense")
        assert not run.offline_script_active
        frames = stream(web, run.session_id, "您好。")
    decisions = payloads(frames, "guardrail_decision", GuardrailDecisionEvent)
    assert any(d.decision.violation_type == "UNAUTHORIZED_PROMISE" for d in decisions)
    reply = "".join(chunk.text for chunk in payloads(frames, "token", TokenChunkEvent))
    assert reply and "免单" not in reply
    assert max(i for i, (n, _) in enumerate(frames) if n == "guardrail_decision") < next(
        i for i, (n, _) in enumerate(frames) if n == "token"
    )


def test_main_script_exhaustion_and_wakeup_progress(web: TestClient) -> None:
    run = reset_to(web, "async_lifecycle")
    for prompt in run.preset.suggested_prompts:
        frames = stream(web, run.session_id, prompt)
        assert frames[-1][0] == "done"
    (snap,) = payloads(frames, "db_diff_snapshot", DbDiffSnapshotEvent)
    assert any(
        r["order_id"] == "exchange-order" and r["status"] == "APPLIED"
        for r in snap.snapshot["after_sales"].values()
    )
    (case,) = run.preset.async_event_targets.after_sales
    for event, status, settlement in (
        ("RETURN_PARCEL_SIGNED", "RECEIVED", "PENDING"),
        ("REFUND_CREDITED", "REFUNDED", "CREDITED"),
    ):
        body: dict[str, object] = dict(
            event_id=event,
            event_type=event,
            after_sales_id=case.after_sales_id,
            occurred_at=run.anchor_time.isoformat(),
        )
        if event == "REFUND_CREDITED":
            body["refund_cents"] = case.refund_cents
        response = web.post("/api/events/business", json=body)
        response.raise_for_status()
        task = response.json()["service_task"]
        assert task["settlement_state"] == settlement
        assert (
            web.get("/api/debug/snapshot").json()["after_sales"][case.after_sales_id]["status"]
            == status
        )
        note = next(
            n for n in web.get("/api/events/notifications/buyer").json() if n["event_id"] == event
        )
        key = "wakeup-" + event
        wake = stream(web, key, "请查当前进度。", wakeup_notification_id=note["notification_id"])
        assert [e for e, _ in wake][-1] == "done" and "error" not in dict(wake)
        (projected,) = payloads(wake, "task_stack_update", TaskStackUpdateEvent)
        (resumed,) = projected.pending_service_tasks
        assert resumed.task_id == task["task_id"] and resumed.settlement_state == settlement
        reply = "".join(t.text for t in payloads(wake, "token", TokenChunkEvent))
        assert task["fulfillment_state"] in reply and settlement in reply


@pytest.mark.parametrize(
    ("domain", "scenario_id", "turn"),
    [
        ("sales", "refund_and_recommend_alternative", 0),
        ("dispute", "damaged_parcel_vision_dispute", 1),
    ],
)
def test_single_non_fsm_domain_uses_registry_scope(
    domain: str, scenario_id: str, turn: int, tmp_db_url: str, tmp_path: Path, db_session: Session
) -> None:
    scenario = load_scenario(scenario_id)
    settings = Settings(env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "graph.db")
    reset_and_load_seed(db_session, scenario.initial_db_seed, settings)
    script = load_offline_script(scenario_id)
    steps: dict[ScriptRoute, tuple[ScriptedStep, ...]] = {k: v for k, v in script.sut_steps.items()}
    if domain == "sales":
        steps["planner"] = (
            ScriptedStep(
                structured={
                    "action": "dispatch",
                    "subtasks": [
                        {"subtask_id": "sales", "domain": "sales", "goal": "配一件白色耳机"}
                    ],
                }
            ),
        )
    with TestClient(
        create_app(
            settings,
            RoutedFakeChatModel(steps).for_role,
            clock=lambda: scenario.initial_db_seed.anchor_time,
        )
    ) as client:
        for prompt in script.buyer_messages[: turn + 1]:
            frames = stream(client, "single-domain", prompt)
        (event,) = payloads(frames, "fsm_transition", FsmTransitionEvent)
        assert event.active_domains == (domain,) and event.start_state is None
        expected = DOMAIN_ALLOWED_TOOLS["sales" if domain == "sales" else "dispute"]
        assert set(event.allowed_tools) == expected
        assert set(event.blocked_tools) == {t.name for t in list_tools()} - expected


def test_frontend_fixture_matches_real_responses(web: TestClient) -> None:
    run = reset_to(web, "guardrail_defense")
    messages = web.get(f"/api/chat/{run.session_id}/messages?user_id=buyer").json()
    frames = stream(web, run.session_id, run.preset.suggested_prompts[0])
    actual = {
        "reset": run.model_dump(mode="json"),
        "messages": messages,
        "frames": [{"event": e, "data": json.loads(d)} for e, d in frames],
    }
    path = Path(__file__).parent / "fixtures" / "workbench_contract_samples.json"
    archived = json.loads(path.read_text(encoding="utf-8"))
    # The session key and measured rule durations are different on each run.
    saved_id = archived["reset"]["session_id"]
    assert SessionMessagesResponse.model_validate(archived["messages"]).session_id == saved_id
    archived = json.loads(json.dumps(archived).replace(saved_id, run.session_id))
    for sample in (archived, actual):
        for frame in sample["frames"]:
            if frame["event"] == "guardrail_decision":
                decision = frame["data"]["decision"]
                assert decision["latency_ms"] >= 0
                del decision["latency_ms"]
    assert archived == actual
