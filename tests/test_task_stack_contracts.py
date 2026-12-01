import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import Session

from shoppilot.api.error_handlers import register_error_handlers
from shoppilot.config import Settings
from shoppilot.contracts import (
    ChatRequest,
    ChatResponse,
    DisambiguationCard,
    EntityBinding,
    EntryContext,
    SubtaskSpec,
    TaskFrame,
    TaskFrameSummary,
)
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.guardrail import GuardrailDecision, OutputFactContext
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.guardrails.output_rules import inspect_output_rules
from shoppilot.services.queries_catalog import shop_exists
from shoppilot.services.queries_orders import list_user_order_candidates


@pytest.mark.parametrize(
    "entry",
    [
        {"entry_type": "platform", "order_id": "a"},
        {"entry_type": "shop"},
        {"entry_type": "shop", "shop_id": "s", "product_id": "p"},
        {"entry_type": "product", "sku_id": "sku"},
        {"entry_type": "product", "product_id": "p", "order_id": "a"},
        {"entry_type": "order", "item_id": "i"},
        {"entry_type": "order", "order_id": "a", "sku_id": "sku"},
    ],
)
def test_chat_rejects_inconsistent_entry(entry: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(
            {"session_id": "s", "user_id": "u", "message": "查单", "entry_context": entry}
        )


@pytest.mark.parametrize(
    "entry",
    [
        {"entry_type": "platform"},
        {"entry_type": "shop", "shop_id": "s"},
        {"entry_type": "product", "product_id": "p", "sku_id": "sku", "shop_id": "s"},
        {"entry_type": "order", "order_id": "a", "item_id": "i"},
        {"entry_type": "order", "order_id": "a"},
    ],
)
def test_supported_entry_survives_chat_wire(entry: dict[str, str]) -> None:
    request = ChatRequest(
        session_id="s",
        user_id="u",
        message="查单",
        entry_context=EntryContext.model_validate(entry),
    )
    assert json.loads(request.model_dump_json(exclude_none=True))["entry_context"] == entry


@pytest.mark.parametrize(
    "data", [{"item_id": "i"}, {"order_version": 1}, {"order_id": "a", "order_version": 0}]
)
def test_rejects_unbound_order_details(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EntityBinding.model_validate(data)


def test_frame_roundtrip_and_public_summary_share_only_domain_state_projection() -> None:
    frame = TaskFrame(
        frame_id="return",
        domain="after_sales",
        goal="退货",
        binding=EntityBinding(order_id="a", item_id="i", order_version=2),
        status="suspended",
        suspended_at_turn=4,
        write_epoch_at_suspend=1,
        reconfirm_required=True,
        domain_state={
            "fsm_state": "AWAITING_USER_CONFIRM",
            "user_confirmed": False,
            "private": "note",
        },
    )
    restored = TaskFrame.model_validate_json(frame.model_dump_json(), strict=True)
    assert restored == frame
    checkpoint = json.loads(frame.model_dump_json())
    assert "fsm_state" not in checkpoint and "user_confirmed" not in checkpoint
    with pytest.raises(ValidationError):
        TaskFrame.model_validate({**checkpoint, "user_confirmed": True})
    public = ChatResponse(
        session_id="s",
        reply="请确认",
        fsm_state="AWAITING_USER_CONFIRM",
        allowed_tools=(),
        active_frame_id="return",
        task_stack=(TaskFrameSummary.from_frame(restored),),
    )
    summary = json.loads(public.model_dump_json(exclude_none=True))["task_stack"][0]
    assert summary["fsm_state"] == "AWAITING_USER_CONFIRM" and summary["binding"]["order_id"] == "a"
    assert "domain_state" not in summary and "reconfirm_required" not in summary


def test_disambiguation_requires_multiple_concrete_options_and_integer_cents() -> None:
    option = {
        "option_id": "1",
        "order_id": "a",
        "item_id": "i",
        "sku_id": "sku",
        "product_name": "耳机",
        "specs_summary": "白色",
        "order_status": "DELIVERED",
        "paid_cents": 29900,
        "created_at": "2026-01-01T00:00:00Z",
    }
    card = {"frame_id": "f", "domain": "after_sales", "reason": "多笔订单", "prompt": "请选择"}
    with pytest.raises(ValidationError):
        DisambiguationCard.model_validate({**card, "options": [option]})
    second = {**option, "option_id": "2", "order_id": "b", "item_id": "j"}
    with pytest.raises(ValidationError):
        DisambiguationCard.model_validate(
            {**card, "options": [option, {**second, "paid_cents": 2.5}]}
        )
    reply = ChatResponse.model_validate(
        {
            "session_id": "s",
            "reply": "请选择",
            "fsm_state": "INIT",
            "allowed_tools": [],
            "disambiguation": {**card, "options": [option, second]},
        }
    )
    assert reply.disambiguation and [o.order_id for o in reply.disambiguation.options] == ["a", "b"]


def test_legacy_chat_and_planner_wire_and_optional_entity_clues() -> None:
    spec = {"subtask_id": "lookup", "domain": "order", "goal": "查物流"}
    assert SubtaskSpec.model_validate(spec).entity_clues is None
    extracted = SubtaskSpec.model_validate(
        {**spec, "entity_clues": {"explicit_order_id": "a", "price_hint_cents": 29900}}
    )
    assert extracted.entity_clues and extracted.entity_clues.explicit_order_id == "a"
    assert ChatRequest(session_id="s", user_id="u", message="查物流").entry_context is None
    reply = ChatResponse(session_id="s", reply="好", allowed_tools=(), fsm_state="INIT")
    assert (
        not {"active_frame_id", "task_stack", "disambiguation"}
        & json.loads(reply.model_dump_json(exclude_none=True)).keys()
    )


@pytest.mark.parametrize("key", ["MAX_OPEN_TASK_FRAMES", "SUSPENDED_CONFIRM_TTL_SECONDS"])
def test_task_settings_decode_positive_environment_limits(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHOPPILOT_" + key, "17")
    assert getattr(Settings(), key.lower()) == 17
    monkeypatch.setenv("SHOPPILOT_" + key, "0")
    with pytest.raises(ValidationError):
        Settings()


def test_binding_conflict_has_safe_http_message_and_internal_audit_category() -> None:
    app = FastAPI()
    register_error_handlers(app)
    code = ErrorCode.ENTITY_BINDING_MISMATCH

    @app.get("/operation")
    def conflict() -> None:
        raise ShopPilotDomainError(code, code.value, "private")

    with TestClient(app) as client:
        reply = client.get("/operation")
    assert reply.status_code == 409 and reply.json()["error_code"] == code.value
    assert code.value not in reply.json()["message"] and "private" not in reply.text
    decision = GuardrailDecision.model_validate(
        {
            "layer": "tool",
            "allowed": False,
            "rule_id": "tool.entity_binding",
            "violation_type": code.value,
            "latency_ms": 0,
        }
    )
    assert (
        inspect_output_rules(str(decision.violation_type), OutputFactContext(fsm_state="INIT"))
        == "INTERNAL_LEAK"
    )


def test_candidate_page_keeps_all_lines_with_their_paid_amounts_and_owner(
    db_session: Session,
) -> None:
    seed = builtin_seed_path(BuiltinSeed.MULTI_ORDER)
    settings = Settings(env="test")
    first = reset_and_load_seed(db_session, seed, settings)
    assert reset_and_load_seed(db_session, seed, settings).db_state_hash == first.db_state_hash
    page = list_user_order_candidates(db_session, "buyer", limit=1)
    assert [(r.order_id, r.item_id, r.paid_cents) for r in page] == [
        ("pending-kit", "kit-bank", 15900),
        ("pending-kit", "kit-cable", 1900),
    ]
    rows = list_user_order_candidates(db_session, "buyer")
    assert [r.created_at for r in rows] == sorted((r.created_at for r in rows), reverse=True)
    audio = list_user_order_candidates(db_session, "buyer", shop_id="audio")
    assert {(r.status, r.product_name, r.specs["颜色"]) for r in audio} == {
        ("DELIVERED", "通勤入耳耳机", "黑色"),
        ("DELIVERED", "头戴降噪耳机", "白色"),
    }
    assert all(r.delivered_at and r.version == 1 and r.shop_id == "audio" for r in audio)
    assert any(r.status == "SHIPPED" and r.category == "充电宝" for r in rows)
    other = list_user_order_candidates(db_session, "member")
    assert other and {r.order_id for r in other}.isdisjoint(r.order_id for r in rows)
    assert not list_user_order_candidates(db_session, "buyer", limit=0)
    assert shop_exists(db_session, "audio") and shop_exists(db_session, "power")
    assert not shop_exists(db_session, "missing")
