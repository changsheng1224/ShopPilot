"""Exercise buyer-visible turns against seeded SQLite databases and both chat entry points."""

import io
import json
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import JsonValue, TypeAdapter
from sqlalchemy.orm import Session

from shoppilot.agents.aggregator import ModelFor
from shoppilot.api.app import create_app
from shoppilot.cli import main
from shoppilot.config import Settings
from shoppilot.contracts.fsm import AfterSalesIntent, ChatResponse, FsmTurnTrace
from shoppilot.contracts.policy import RefundQuote
from shoppilot.db.snapshot import SnapshotDiff, diff_db_snapshots, export_db_snapshot
from shoppilot.llm import ChatModelProtocol, ToolCallProposal
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep, ScriptRoute
from shoppilot.services.mutations import advance_after_sales_status


@dataclass(frozen=True)
class Claim:
    intent: AfterSalesIntent
    order: str
    item: str
    seed: str = "demo_base.yaml"
    goods: int = 10000
    freight: int = 0
    reason: str = "DAMAGED"
    requested: int | None = None


RETURN = Claim("RETURN_REFUND", "recent-delivery", "recent-headset")
CASH = Claim("REFUND_ONLY", "paid", "paid-a", "policy_pricing_cases.yaml", freight=600)
EXCHANGE = replace(RETURN, intent="EXCHANGE", goods=0)
ADDRESS = Claim("CHANGE_ADDRESS", "awaiting-dispatch", "")
NEW_ADDRESS = "演练地址丙"


def call(name: str, **args: JsonValue) -> ToolCallProposal:
    return ToolCallProposal(name=name, id=name, args=args)


def conversation(case: Claim) -> list[ScriptedStep]:
    hints: dict[str, JsonValue] = {"intent": case.intent, "order_id": case.order}
    eligibility: dict[str, JsonValue] = {"order_id": case.order, "action_type": case.intent}
    reads = []
    if case.intent == "CHANGE_ADDRESS":
        hints["new_address"] = NEW_ADDRESS
        write = call("update_shipping_address", order_id=case.order, new_address=NEW_ADDRESS)
    else:
        line: dict[str, JsonValue] = {"item_id": case.item, "reason_code": case.reason}
        if case.intent == "EXCHANGE":
            line["target_sku_id"] = "white"
        else:
            reads.append(
                call(
                    "calculate_refund_quote",
                    order_id=case.order,
                    item_ids=[case.item],
                    reason_code=case.reason,
                )
            )
        hints.update(line, reason="买家申请售后")
        eligibility.update(line)
        if case.requested is not None:
            hints["refund_cents"] = eligibility["requested_refund_cents"] = case.requested
        write = call(
            "create_after_sales_request",
            **line,
            order_id=case.order,
            after_sales_type=case.intent,
            reason="买家申请售后",
            refund_cents=case.goods,
            shipping_refund_cents=case.freight,
        )
    return [
        ScriptedStep(structured=hints),
        ScriptedStep(tool_calls=(call("get_order_detail", order_id=case.order),)),
        ScriptedStep(tool_calls=(call("check_after_sales_eligibility", **eligibility), *reads)),
        ScriptedStep(structured={"action": "confirm"}),
        ScriptedStep(tool_calls=(write,)),
    ]


def route_case() -> ScriptedStep:
    return ScriptedStep(
        structured={
            "action": "dispatch",
            "subtasks": [
                {"subtask_id": "after_sales", "domain": "after_sales", "goal": "办理或查询售后"}
            ],
        }
    )


def case_model(
    steps: list[ScriptedStep] | ScriptedFakeChatModel, turns: int = 1, *, reviews: int = 0
) -> ModelFor:
    planner = ScriptedFakeChatModel([route_case()] * turns)
    reviewer = ScriptedFakeChatModel([ScriptedStep(structured={"compliant": True})] * reviews)
    specialist = ScriptedFakeChatModel(steps) if isinstance(steps, list) else steps

    def model(route: ScriptRoute) -> ChatModelProtocol:
        if route == "planner":
            return planner
        if route == "reviewer":
            return reviewer
        assert route == ("after_sales", "after_sales"), route
        return specialist

    return model


def case_script(steps: list[ScriptedStep], turns: int) -> bytes:
    return TypeAdapter(dict[str, list[ScriptedStep]]).dump_json(
        {"planner": [route_case()] * turns, "after_sales": steps}
    )


@pytest.fixture
def config(tmp_db_url: str, tmp_path: Path) -> Settings:
    return Settings(env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "chat.db")


def chat(web: TestClient, message: str, session: str = "buyer-case") -> ChatResponse:
    result = web.post(
        "/api/chat?debug_fsm=true",
        json={"user_id": "buyer", "session_id": session, "message": message},
    )
    result.raise_for_status()
    return ChatResponse.model_validate(result.json())


def check_confirmation(case: Claim, card: FsmTurnTrace, entity: str, changes: SnapshotDiff) -> None:
    assert card.end_state == "AWAITING_USER_CONFIRM"
    assert set(changes) == (
        {"orders", "idempotency_records"}
        if case.intent == "CHANGE_ADDRESS"
        else {"after_sales", "orders", "idempotency_records", "service_tasks"}
    )
    (receipt,) = changes["idempotency_records"].values()
    assert receipt["operation"] == "added"
    stored = receipt["fields"]["response_snapshot_json"]["after"]
    assert isinstance(stored, dict) and stored["entity_id"] == entity
    fields = {"version": {"before": 1, "after": 2}}
    if case.intent == "CHANGE_ADDRESS":
        assert entity == case.order
        assert changes["orders"] == {
            entity: {
                "operation": "updated",
                "fields": {
                    **fields,
                    "shipping_address": {"before": "演练地址甲", "after": NEW_ADDRESS},
                },
            }
        }
        return
    assert changes["orders"] == {case.order: {"operation": "updated", "fields": fields}}
    assert set(changes["after_sales"]) == {entity}
    (task,) = changes["service_tasks"].values()
    assert task["operation"] == "added"
    task_fields = {key: value["after"] for key, value in task["fields"].items()}
    assert task_fields["after_sales_id"] == entity and task_fields["order_id"] == case.order
    assert task_fields["application_state"] == "APPLIED"
    assert task_fields["conversation_state"] == "ACTIVE"
    assert (task_fields["fulfillment_state"], task_fields["settlement_state"]) == {
        "RETURN_REFUND": ("RETURNING", "PENDING"),
        "REFUND_ONLY": ("NONE", "PENDING"),
        "EXCHANGE": ("RETURNING", "NONE"),
    }[case.intent]
    added = changes["after_sales"][entity]
    assert added["operation"] == "added"
    row = {k: v["after"] for k, v in added["fields"].items()}
    assert (
        row["order_id"],
        row["item_id"],
        row["after_sales_type"],
        row["status"],
        row["refund_id"],
    ) == (case.order, case.item, case.intent, "APPLIED", None)
    amounts = row["refund_cents"], row["shipping_refund_cents"]
    assert amounts == (case.goods, case.freight)
    if case.intent == "EXCHANGE":
        assert row["target_sku_id"] == "white"
    else:
        (quote,) = (
            RefundQuote.model_validate(c.result.facts)
            for n in card.nodes
            for c in n.calls
            if c.result.tool_name == "calculate_refund_quote"
        )
        assert amounts == (quote.max_refundable_cents, quote.shipping_refund_cents)


@pytest.mark.parametrize("case", [RETURN, CASH, EXCHANGE, ADDRESS], ids=lambda c: c.intent)
def test_http_confirmed_business_diff(case: Claim, db_session: Session, config: Settings) -> None:
    with TestClient(create_app(config, case_model(conversation(case), 2))) as web:
        web.post("/api/debug/reset-seed", json={"seed_file": case.seed}).raise_for_status()
        before = export_db_snapshot(db_session, include_idempotency=True)
        db_session.rollback()
        card = chat(web, "申请售后")
        assert card.trace and export_db_snapshot(db_session, include_idempotency=True) == before
        db_session.rollback()
        settled = chat(web, "确认")
        assert settled.fsm_state == "SETTLED" and settled.entity_id
        after = export_db_snapshot(db_session, include_idempotency=True)
        check_confirmation(case, card.trace, settled.entity_id, diff_db_snapshots(before, after))


@pytest.mark.parametrize("case", [RETURN, CASH, EXCHANGE, ADDRESS], ids=lambda c: c.intent)
def test_console_confirmed_business_diff(
    case: Claim,
    config: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = tmp_path / "model.json"
    script.write_bytes(case_script(conversation(case), 2))
    monkeypatch.setenv("SHOPPILOT_DB_URL", config.db_url)
    monkeypatch.setenv("SHOPPILOT_CHECKPOINT_DB_PATH", str(config.checkpoint_db_path))
    monkeypatch.setenv("SHOPPILOT_ENV", "test")
    monkeypatch.setenv("SHOPPILOT_LLM_PROVIDER", "fake")
    monkeypatch.setattr(sys, "stdin", io.StringIO("申请售后\n确认\n"))
    assert (
        main(
            [
                "chat",
                "--user",
                "buyer",
                "--scenario",
                case.seed,
                "--model-script",
                str(script),
                "--debug-fsm",
            ]
        )
        == 0
    )
    card, settled = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    assert card["db_diff"] == {} and settled["fsm_state"] == "SETTLED"
    check_confirmation(
        case, FsmTurnTrace.model_validate(card["trace"]), settled["entity_id"], settled["db_diff"]
    )


def test_changed_card_survives_restart_and_requires_its_owner(
    db_session: Session, config: Settings
) -> None:
    exchange = conversation(EXCHANGE)
    modify = ScriptedStep(
        structured={"action": "modify", "changes": {"intent": "EXCHANGE", "target_sku_id": "white"}}
    )
    script = [*conversation(RETURN)[:3], modify, exchange[2]]
    with TestClient(create_app(config, case_model(script, 2))) as web:
        reset = web.post("/api/debug/reset-seed", json={"seed_file": RETURN.seed})
        reset.raise_for_status()
        anchor = datetime.fromisoformat(reset.json()["anchor_time"])
        before = export_db_snapshot(db_session, include_idempotency=True)
        db_session.rollback()
        original = chat(web, "申请退货退款")
        assert original.fsm_state == "AWAITING_USER_CONFIRM" and "10000" in original.reply
        revised = chat(web, "改换白色")
        assert revised.trace and "white" in revised.reply
        assert any(n.fsm_state == "CHECK_ELIGIBILITY" for n in revised.trace.nodes)
    with TestClient(create_app(config, case_model(exchange[3:]), clock=lambda: anchor)) as web:
        other = web.post(
            "/api/chat", json={"user_id": "member", "session_id": "buyer-case", "message": "确认"}
        )
        assert other.status_code == 404
        assert export_db_snapshot(db_session, include_idempotency=True) == before
        db_session.rollback()
        settled = chat(web, "确认换货")
        assert settled.fsm_state == "SETTLED" and settled.entity_id
        after = export_db_snapshot(db_session, include_idempotency=True)
        check_confirmation(
            EXCHANGE, revised.trace, settled.entity_id, diff_db_snapshots(before, after)
        )


def test_expired_no_reason_return_leaves_no_writes(db_session: Session, config: Settings) -> None:
    late = Claim("RETURN_REFUND", "outside", "outside-a", CASH.seed, reason="NO_REASON")
    with TestClient(create_app(config, case_model(conversation(late)[:3]))) as web:
        web.post("/api/debug/reset-seed", json={"seed_file": late.seed}).raise_for_status()
        before = export_db_snapshot(db_session, include_idempotency=True)
        db_session.rollback()
        result = chat(web, "七天无理由退货")
        assert result.fsm_state == "INIT" and result.trace
        last = result.trace.nodes[-1]
        assert (last.fsm_state, last.event) == ("CHECK_ELIGIBILITY", "deny")
        assert last.calls[0].result.facts["policy_rule_id"] == "RETURN_WINDOW_EXPIRED"
        assert (
            diff_db_snapshots(before, export_db_snapshot(db_session, include_idempotency=True))
            == {}
        )


def test_previous_refund_counts_toward_manual_review(db_session: Session, config: Settings) -> None:
    first = Claim("REFUND_ONLY", "large", "large-a", CASH.seed, requested=10000)
    second = replace(first, requested=10001, goods=10001)
    script = [*conversation(first), *conversation(second)[:3]]
    with TestClient(create_app(config, case_model(script, 4, reviews=2))) as web:
        web.post("/api/debug/reset-seed", json={"seed_file": first.seed}).raise_for_status()
        assert chat(web, "申请部分赔付").fsm_state == "AWAITING_USER_CONFIRM"
        receipt = chat(web, "确认")
        assert receipt.entity_id and receipt.fsm_state == "SETTLED"
        advance_after_sales_status(
            db_session,
            after_sales_id=receipt.entity_id,
            expected_version=1,
            target_status="APPROVED",
            idempotency_key="approve",
        )
        advance_after_sales_status(
            db_session,
            after_sales_id=receipt.entity_id,
            expected_version=2,
            target_status="REFUNDED",
            idempotency_key="refund",
        )
        before = export_db_snapshot(db_session, include_idempotency=True)
        db_session.rollback()
        result = chat(web, "再申请赔付 100.01 元", "subsequent")
        assert result.fsm_state == "ESCALATED" and result.trace
        assert result.ownership_state == "PENDING_HANDOFF" and result.handoff_id
        (node,) = (n for n in result.trace.nodes if n.event == "require_human")
        decision = node.calls[0].result.facts
        assert decision["policy_rule_id"] == "REFUND_ABOVE_LIMIT"
        facts = decision["facts"]
        assert isinstance(facts, dict) and facts["cumulative_goods_cents"] == 20001
        followup = chat(web, "进度如何", "subsequent")
        assert followup.ownership_state == "PENDING_HANDOFF"
        assert "记下" in followup.reply and followup.trace is None
        assert (
            diff_db_snapshots(before, export_db_snapshot(db_session, include_idempotency=True))
            == {}
        )
