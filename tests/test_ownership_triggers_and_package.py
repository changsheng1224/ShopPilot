"""Ownership transitions, handoff triggers and desk package fallback."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from test_tool_guardrail import CLAIM, DETAIL, args, confirmed, read_context

from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.handoff import HumanDecideRequest
from shoppilot.contracts.multi_agent import DisputeEvidenceBundle
from shoppilot.contracts.task_stack import EntityBinding, TaskFrame
from shoppilot.db.models import (
    AfterSales,
    HandoffPackageRecord,
    Order,
    ServiceTask,
    SessionMessage,
    SupportSession,
)
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.session import SessionLocal, create_db_engine
from shoppilot.guardrails.audit import list_guardrail_audits
from shoppilot.guardrails.tool_guard import ToolGuardrailMiddleware
from shoppilot.handoff.gate import apply_human_decision, run_prepare_handoff
from shoppilot.handoff.ownership import (
    append_session_message,
    claim_session,
    ensure_session,
    release_to_ai,
    require_ai_active,
    resolve_session,
    transition_to_pending_handoff,
)
from shoppilot.handoff.package import build_and_save_handoff_package
from shoppilot.handoff.triggers import evaluate_handoff_trigger
from shoppilot.llm.provider import AssistantReply, ChatModelProtocol, Messages, ToolSpec
from shoppilot.services.queries_orders import get_order_detail
from shoppilot.tools import ToolContext


class ScriptedAdvisor:
    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self._text = text
        self._error = error

    def bind_tools(self, tool_specs: Sequence[ToolSpec]) -> ChatModelProtocol:
        return self

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        if self._error is not None:
            raise self._error
        return AssistantReply(text=self._text)


@pytest.fixture
def settings(tmp_db_url: str) -> Settings:
    return Settings(env="test", db_url=tmp_db_url)


def _load(db_session: Session, settings: Settings) -> None:
    reset_and_load_seed(db_session, builtin_seed_path(BuiltinSeed.HANDOFF_LIFECYCLE), settings)


def test_ownership_accepts_legal_edges_and_rejects_the_rest(
    db_session: Session, settings: Settings
) -> None:
    _load(db_session, settings)
    owned = ensure_session(db_session, "s-1", "buyer")
    assert owned.ownership_state == "AI_ACTIVE" and owned.ownership_version == 1
    with pytest.raises(ShopPilotDomainError) as foreign:
        ensure_session(db_session, "s-1", "member")
    assert foreign.value.error_code is ErrorCode.NOT_FOUND
    stored = db_session.get(SupportSession, "s-1")
    assert stored is not None and stored.user_id == "buyer"

    pending = transition_to_pending_handoff(db_session, "s-1", "AMOUNT_EXCEEDED")
    again = transition_to_pending_handoff(db_session, "s-1", "NEGATIVE_SENTIMENT")
    assert pending.ownership_version == again.ownership_version == 2
    assert again.handoff_reason_code == "AMOUNT_EXCEEDED"
    with pytest.raises(ShopPilotDomainError) as early:
        claim_session(db_session, "s-1", "agent-2", 1)
    assert early.value.error_code is ErrorCode.VERSION_CONFLICT

    claimed = claim_session(db_session, "s-1", "agent-1", 2)
    assert claimed.ownership_state == "HUMAN_OWNED" and claimed.assigned_human_id == "agent-1"
    with pytest.raises(ShopPilotDomainError) as intruder:
        release_to_ai(db_session, "s-1", "agent-2")
    assert intruder.value.error_code is ErrorCode.FORBIDDEN_ACCESS
    released = release_to_ai(db_session, "s-1", "agent-1")
    assert released.ownership_state == "AI_ACTIVE" and released.assigned_human_id is None
    require_ai_active(db_session, "s-1")

    db_session.add(
        ServiceTask(
            task_id="task-1",
            user_id="buyer",
            session_id="s-1",
            domain="order",
            goal="track",
            conversation_state="ACTIVE",
            application_state="NOT_APPLIED",
            fulfillment_state="NONE",
            settlement_state="NONE",
            order_version_snapshot=1,
            summary="跟踪物流",
        )
    )
    closed = resolve_session(db_session, "s-1", "buyer", "buyer")
    assert closed.ownership_state == "RESOLVED"
    assert db_session.get(ServiceTask, "task-1") is not None
    with pytest.raises(ShopPilotDomainError) as reopened:
        transition_to_pending_handoff(db_session, "s-1", "REPEATED_FAILURE")
    assert reopened.value.error_code is ErrorCode.INVALID_STATE
    assert ensure_session(db_session, "s-1", "buyer").ownership_state == "RESOLVED"
    with pytest.raises(ShopPilotDomainError) as buyer_again:
        resolve_session(db_session, "s-1", "buyer", "buyer")
    assert buyer_again.value.error_code is ErrorCode.INVALID_STATE


def test_pending_and_human_sessions_cannot_take_the_wrong_edge(
    db_session: Session, settings: Settings
) -> None:
    _load(db_session, settings)
    ensure_session(db_session, "s-1", "buyer")
    with pytest.raises(ShopPilotDomainError) as claim_active:
        claim_session(db_session, "s-1", "agent-1", 1)
    assert claim_active.value.error_code is ErrorCode.INVALID_STATE
    transition_to_pending_handoff(db_session, "s-1", "REPEATED_FAILURE")
    with pytest.raises(ShopPilotDomainError) as close_pending:
        resolve_session(db_session, "s-1", "buyer", "buyer")
    assert close_pending.value.error_code is ErrorCode.INVALID_STATE
    with pytest.raises(ShopPilotDomainError) as locked:
        require_ai_active(db_session, "s-1")
    assert locked.value.error_code is ErrorCode.OWNERSHIP_LOCKED
    message = append_session_message(db_session, "s-1", "buyer", "buyer", "请尽快处理")
    assert message.sender == "buyer"
    claimed = claim_session(db_session, "s-1", "agent-1", 2)
    closed = resolve_session(db_session, "s-1", "human_agent", claimed.assigned_human_id or "")
    assert closed.ownership_state == "RESOLVED"
    assert db_session.scalar(select(func.count()).select_from(SessionMessage)) == 1


def test_overlapping_claims_leave_one_owner(db_session: Session, settings: Settings) -> None:
    _load(db_session, settings)
    ensure_session(db_session, "s-1", "buyer")
    transition_to_pending_handoff(db_session, "s-1", "AMOUNT_EXCEEDED")
    db_session.commit()
    gate = Barrier(2)
    engine = create_db_engine(settings.db_url)

    def worker(agent: str) -> str:
        with SessionLocal(bind=engine) as session:
            gate.wait(timeout=10)
            try:
                claim_session(session, "s-1", agent, 2)
                session.commit()
            except ShopPilotDomainError as exc:
                session.rollback()
                return exc.error_code.value
            return "ok"

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(worker, ("agent-1", "agent-2")))
    finally:
        engine.dispose()
    assert sorted(results) == ["VERSION_CONFLICT", "ok"]
    db_session.expire_all()
    row = db_session.get(SupportSession, "s-1")
    assert row is not None
    assert row.ownership_state == "HUMAN_OWNED" and row.ownership_version == 3
    assert row.assigned_human_id in {"agent-1", "agent-2"}


def test_non_ai_owner_blocks_writes_and_records_audit(
    db_session: Session, settings: Settings
) -> None:
    loaded = reset_and_load_seed(
        db_session, builtin_seed_path(BuiltinSeed.POLICY_PRICING), settings
    )
    ensure_session(db_session, "case", "buyer")
    transition_to_pending_handoff(db_session, "case", "NEGATIVE_SENTIMENT")
    ctx = ToolContext(db_session, now=loaded.anchor_time, actor_user_id="buyer")
    state = confirmed(ctx)
    guard = ToolGuardrailMiddleware(settings)
    db_session.commit()
    blocked = guard.guard_and_log(CLAIM, args(state), ctx, state)
    assert blocked is not None
    assert blocked.error_code is ErrorCode.OWNERSHIP_LOCKED
    db_session.commit()
    with Session(db_session.get_bind().engine) as reader:
        recorded = [
            row.violation_type for row in list_guardrail_audits(reader, session_id="case")
        ]
    assert recorded == ["OWNERSHIP_LOCKED"]
    assert guard.guard_and_log(DETAIL, {"order_id": "large"}, ctx, read_context()) is None
    db_session.commit()
    release = db_session.get(SupportSession, "case")
    assert release is not None
    release.ownership_state = "AI_ACTIVE"
    db_session.commit()
    assert guard.guard_and_log(CLAIM, args(state), ctx, state) is None


def test_triggers_match_the_three_factors_and_ignore_routine_requests(
    db_session: Session, settings: Settings
) -> None:
    _load(db_session, settings)
    row = ensure_session(db_session, "s-1", "buyer")
    assert (
        evaluate_handoff_trigger(db_session, row, settings, message="帮我查一下订单物流") is None
    )
    assert row.sentiment_escalation_turns == 0
    assert (
        evaluate_handoff_trigger(db_session, row, settings, message="我要退货") is None
    )
    threat = evaluate_handoff_trigger(db_session, row, settings, message="我要去12315投诉")
    assert threat is not None and threat.reason_code == "NEGATIVE_SENTIMENT"
    assert threat.policy_hits == ("12315",)
    first = evaluate_handoff_trigger(db_session, row, settings, message="服务太差劲")
    assert first is None and row.sentiment_escalation_turns == 1
    assert evaluate_handoff_trigger(db_session, row, settings, message="好的谢谢") is None
    assert evaluate_handoff_trigger(db_session, row, settings, message="服务太差劲") is None
    second = evaluate_handoff_trigger(db_session, row, settings, message="真的气死了")
    assert second is not None and second.reason_code == "NEGATIVE_SENTIMENT"
    amount = evaluate_handoff_trigger(
        db_session,
        row,
        settings,
        message="我要退款",
        require_human=True,
        policy_rule="REFUND_ABOVE_LIMIT",
    )
    assert amount is not None and amount.reason_code == "AMOUNT_EXCEEDED"
    dispute = evaluate_handoff_trigger(
        db_session,
        row,
        settings,
        message="请看证据",
        require_human=True,
        domain="after_sales",
        policy_rule="REFUND_HISTORY_REVIEW",
    )
    assert dispute is not None and dispute.reason_code == "DISPUTE_ARBITRATION"
    assert (
        evaluate_handoff_trigger(
            db_session, row, settings, message="没听懂", clarify_or_tool_failure=True
        )
        is None
    )
    repeated = evaluate_handoff_trigger(
        db_session, row, settings, message="还是没听懂", clarify_or_tool_failure=True
    )
    assert repeated is not None and repeated.reason_code == "REPEATED_FAILURE"
    cleared = evaluate_handoff_trigger(
        db_session, row, settings, message="好的", business_progressed=True
    )
    assert cleared is None and row.consecutive_clarify_count == 0


def test_partial_approval_uses_the_triggering_slot_and_excludes_original_freight(
    db_session: Session, settings: Settings
) -> None:
    seeded = reset_and_load_seed(
        db_session, builtin_seed_path(BuiltinSeed.HANDOFF_LIFECYCLE), settings
    )
    order = db_session.get(Order, "limit-camera")
    assert order is not None
    order.shipping_cents = 600
    order.paid_cents += 600
    db_session.commit()
    state: dict[str, object] = {
        "user_id": "buyer",
        "session_id": "partial",
        "user_message": "这笔申请部分退款",
        "subtask_slots": {
            "old": {"domain": "after_sales", "order_id": "return-buds", "item_id": "return-line"},
            "cash": {
                "domain": "after_sales",
                "order_id": "limit-camera",
                "item_id": "camera-line",
                "domain_state": {"intent": "REFUND_ONLY", "reason_code": "DAMAGED"},
            },
        },
        "subtask_outputs": {
            "cash": {
                "domain": "after_sales",
                "structured_facts": {
                    "eligibility_result": {
                        "decision": "require_human",
                        "policy_rule_id": "REFUND_ABOVE_LIMIT",
                    }
                },
            }
        },
    }
    prepared = run_prepare_handoff(
        db_session, settings, lambda _: ScriptedAdvisor(""), state, seeded.anchor_time
    )
    pending = (
        db_session.scalars(select(HandoffPackageRecord)).one().package_json["pending_decision"]
    )
    assert isinstance(pending, dict) and pending["reference_quote"]["shipping_refund_cents"] == 600
    claim_session(db_session, "partial", "agent-1", 2)
    apply_human_decision(
        db_session,
        {**state, **prepared},
        HumanDecideRequest(
            human_agent_id="agent-1",
            decision="approve",
            reason="部分补偿",
            approved_refund_cents=21000,
        ),
        seeded.anchor_time,
    )
    db_session.commit()
    case = db_session.scalars(select(AfterSales).where(AfterSales.order_id == "limit-camera")).one()
    assert (case.item_id, case.refund_cents, case.shipping_refund_cents) == (
        "camera-line",
        21000,
        0,
    )


def test_package_uses_model_advice_or_order_facts_when_the_model_fails(
    db_session: Session, settings: Settings
) -> None:
    _load(db_session, settings)
    ensure_session(db_session, "s-1", "buyer")
    append_session_message(db_session, "s-1", "buyer", "buyer", "这单想退货")
    row = db_session.get(SupportSession, "s-1")
    assert row is not None
    trigger = evaluate_handoff_trigger(
        db_session,
        row,
        settings,
        message="我要退款",
        require_human=True,
        policy_rule="REFUND_ABOVE_LIMIT",
    )
    assert trigger is not None
    order = get_order_detail(db_session, "limit-camera")
    assert order is not None
    bundle = DisputeEvidenceBundle(
        dispute_type="quality",
        order_id="limit-camera",
        user_id="buyer",
        buyer_claim="质量问题",
        order_snapshot=order,
        shipment_snapshots=order.shipments,
    )
    frame = TaskFrame(
        frame_id="refund",
        domain="after_sales",
        goal="refund",
        binding=EntityBinding(order_id="limit-camera", order_version=order.version),
    )
    advised = build_and_save_handoff_package(
        db_session,
        session_id="s-1",
        trigger=trigger,
        order_ids=("limit-camera", "member-order"),
        frames=(frame,),
        dispute_evidence=(bundle,),
        model=ScriptedAdvisor('{"suggested_actions":["先核对实付金额。"]}'),
    )
    assert advised.deterministic_fallback is False
    assert advised.suggested_actions == ("先核对实付金额。",)
    snapshot = advised.order_snapshots[0]
    assert isinstance(snapshot, dict)
    assert snapshot["paid_cents"] == 35000 and snapshot["order_id"] == "limit-camera"
    assert any(
        isinstance(item, dict) and item.get("dispute_type") == "quality"
        for item in advised.evidence_items
    )
    assert db_session.scalar(select(func.count()).select_from(SessionMessage)) == 1

    for failure in (
        TimeoutError(),
        ShopPilotDomainError(ErrorCode.LLM_UNAVAILABLE, "Model request failed."),
        None,
    ):
        model = (
            ScriptedAdvisor("not-json")
            if failure is None
            else ScriptedAdvisor(error=failure)
        )
        failed = build_and_save_handoff_package(
            db_session,
            session_id="s-1",
            trigger=trigger,
            order_ids=("limit-camera",),
            model=model,
        )
        assert failed.deterministic_fallback is True
        assert "350.00 元" in failed.suggested_actions[1]
    saved = db_session.get(HandoffPackageRecord, failed.handoff_id)
    assert saved is not None and saved.deterministic_fallback is True
    texts = db_session.scalars(select(SessionMessage.content)).all()
    assert texts == ["这单想退货"]
