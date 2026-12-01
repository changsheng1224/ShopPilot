"""Pre-dispatch decisions against real orders, confirmed quotes and durable receipts."""

from dataclasses import replace
from datetime import timedelta

import pytest
from pydantic import JsonValue
from sqlalchemy import event
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.confirmation import build_idempotency_key, confirmation_business_args
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.fsm import ConfirmationSnapshot
from shoppilot.contracts.guardrail import GuardViolationType
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.guardrails.audit import list_guardrail_audits
from shoppilot.guardrails.tool_guard import ToolGuardContext, ToolGuardrailMiddleware
from shoppilot.pricing.refund import calculate_refund_quote
from shoppilot.tools import ToolContext, invoke_tool

CLAIM = "create_after_sales_request"
DETAIL = "get_order_detail"


@pytest.fixture
def ctx(db_session: Session) -> ToolContext:
    seed = reset_and_load_seed(
        db_session, builtin_seed_path(BuiltinSeed.POLICY_PRICING), Settings(env="test")
    )
    return ToolContext(db_session, now=seed.anchor_time, actor_user_id="buyer")


@pytest.fixture
def guard() -> ToolGuardrailMiddleware:
    return ToolGuardrailMiddleware(Settings(env="test"))


def confirmed(
    ctx: ToolContext, order: str = "large", goods: int = 15000, freight: int = 0, turn: int = 2
) -> ToolGuardContext:
    quote = calculate_refund_quote(
        ctx.session,
        order_id=order,
        item_ids=[order + "-a"],
        reason_code="DAMAGED",
        now=ctx.instant(),
    )
    card = ConfirmationSnapshot(
        intent="REFUND_ONLY",
        order_id=order,
        order_version=quote.order_version,
        confirm_turn_id=turn,
        item_id=order + "-a",
        reason_code="DAMAGED",
        reason="货损",
        refund_cents=goods,
        shipping_refund_cents=freight,
        quote_hash=quote.quote_hash,
    )
    return ToolGuardContext(
        session_id="case",
        fsm_state="EXECUTE_MUTATION",
        intent=card.intent,
        actor_user_id="buyer",
        user_confirmed=True,
        injection_risk="none",
        session_write_count=0,
        allowed_tools=frozenset({CLAIM}),
        confirmation_snapshot=card,
        refund_quote=quote,
    )


def args(state: ToolGuardContext) -> dict[str, JsonValue]:
    card = state.confirmation_snapshot
    assert card
    return confirmation_business_args(card)


def read_context() -> ToolGuardContext:
    return ToolGuardContext(
        session_id="case",
        fsm_state="IDENTIFY_ORDER",
        actor_user_id="buyer",
        allowed_tools=frozenset({DETAIL}),
    )


@pytest.mark.parametrize("write", [False, True])
def test_foreign_order_is_audited_without_business_changes(
    ctx: ToolContext, guard: ToolGuardrailMiddleware, write: bool
) -> None:
    state = confirmed(ctx) if write else read_context()
    state = state.model_copy(update={"actor_user_id": "member"})
    actor = replace(ctx, actor_user_id="member")
    name = CLAIM if write else DETAIL
    proposal: dict[str, JsonValue] = args(state) if write else {"order_id": "large"}
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    denied = guard.guard_and_log(name, proposal, actor, state)
    assert denied and denied.error_code == ErrorCode.GUARDRAIL_BLOCKED
    assert denied.policy_notice and "IDOR" not in denied.policy_notice
    with Session(ctx.session.get_bind().engine) as reader:
        records = list_guardrail_audits(reader, session_id="case")
        assert [r.violation_type for r in records] == ["IDOR"]
        assert records[0].guard_layer == "tool" and records[0].latency_ms >= 0
        assert export_db_snapshot(reader, include_idempotency=True) == before


@pytest.mark.parametrize("actor,allowed", [("member", True), ("buyer", False), ("", True)])
def test_memory_rejections_precede_sql(
    ctx: ToolContext, guard: ToolGuardrailMiddleware, actor: str, allowed: bool
) -> None:
    state = read_context()
    if not allowed:
        state = state.model_copy(update={"allowed_tools": frozenset()})
    sql: list[str] = []
    engine = ctx.session.get_bind().engine

    def observe(*_: object) -> None:
        sql.append("SQL")

    event.listen(engine, "before_cursor_execute", observe)
    try:
        decision = guard.evaluate(
            DETAIL, {"order_id": "large"}, replace(ctx, actor_user_id=actor), state
        )
    finally:
        event.remove(engine, "before_cursor_execute", observe)
    assert decision.violation_type == "STATE_VIOLATION" and not sql
    result = guard.guard_and_log(
        DETAIL, {"order_id": "large"}, replace(ctx, actor_user_id=actor), state
    )
    assert result and result.error_code == ErrorCode.TOOL_NOT_ALLOWED_IN_STATE


@pytest.mark.parametrize(
    "bad",
    [
        {"refund_cents": -1},
        {"refund_cents": True},
        {"reason": "字" * 501},
        {"refund_cents": float("nan")},
        {"refund_cents": float("inf")},
        {"idempotency_key": "client"},
    ],
)
def test_invalid_proposal_is_audited(
    ctx: ToolContext, guard: ToolGuardrailMiddleware, bad: dict[str, JsonValue]
) -> None:
    state = confirmed(ctx)
    result = guard.guard_and_log(CLAIM, {**args(state), **bad}, ctx, state)
    assert result and result.error_code == ErrorCode.VALIDATION_ERROR
    ctx.session.rollback()
    assert [r.violation_type for r in list_guardrail_audits(ctx.session, session_id="case")] == [
        "SCHEMA_VIOLATION"
    ]


@pytest.mark.parametrize(
    "change,violation",
    [
        ({"refund_cents": 30001}, "AMOUNT_EXCEEDED"),
        ({"refund_cents": 20001}, "AMOUNT_EXCEEDED"),
        ({"shipping_refund_cents": 1}, "AMOUNT_EXCEEDED"),
        ({"reason": "不同原因"}, "UNCONFIRMED_WRITE"),
        ({"item_id": "inside-a"}, "IDOR"),
    ],
)
def test_original_proposal_checked_before_confirmation(
    ctx: ToolContext,
    guard: ToolGuardrailMiddleware,
    change: dict[str, JsonValue],
    violation: GuardViolationType,
) -> None:
    state = confirmed(ctx)
    result = guard.guard_and_log(CLAIM, {**args(state), **change}, ctx, state)
    assert result and result.facts["violation_type"] == violation
    if violation == "AMOUNT_EXCEEDED":
        assert result.facts["fallback_action"] == "escalate"


@pytest.mark.parametrize(
    "update,violation",
    [
        ({"user_confirmed": False}, "UNCONFIRMED_WRITE"),
        ({"confirmation_snapshot": None}, "UNCONFIRMED_WRITE"),
        ({"injection_risk": "high"}, "PROMPT_INJECTION"),
        ({"session_write_count": 3}, "WRITE_QUOTA_EXCEEDED"),
    ],
)
def test_write_requires_capacity_and_safe_confirmation(
    ctx: ToolContext,
    guard: ToolGuardrailMiddleware,
    update: dict[str, object],
    violation: GuardViolationType,
) -> None:
    state = confirmed(ctx)
    result = guard.evaluate(CLAIM, args(state), ctx, state.model_copy(update=update))
    assert result.violation_type == violation and not result.allowed


def test_read_and_separate_freight_allowance(ctx: ToolContext) -> None:
    from shoppilot.contracts.config import load_policy_config

    ctx = replace(
        ctx, policy=load_policy_config().model_copy(update={"auto_refund_max_cents": 10000})
    )
    guard = ToolGuardrailMiddleware(Settings())
    state = confirmed(ctx, "paid", 10000, 600)
    assert guard.guard_and_log(DETAIL, {"order_id": "paid"}, ctx, read_context()) is None
    assert guard.guard_and_log(CLAIM, args(state), ctx, state) is None
    assert list_guardrail_audits(ctx.session, session_id="case") == []


def test_partial_goods_refund_has_no_freight_allowance(
    ctx: ToolContext, guard: ToolGuardrailMiddleware
) -> None:
    state = confirmed(ctx, "paid", 9900, 600)
    decision = guard.evaluate(CLAIM, args(state), ctx, state)
    assert decision.violation_type == "AMOUNT_EXCEEDED"


def test_ticket_requires_accessible_order(ctx: ToolContext, guard: ToolGuardrailMiddleware) -> None:
    name = "escalate_to_human_ticket"
    state = read_context().model_copy(update={"allowed_tools": frozenset({name})})
    proposal: dict[str, JsonValue] = {
        "order_id": "missing-order",
        "user_id": "buyer",
        "idempotency_key": "ticket",
        "category": "delivery",
        "summary": "查询进度",
        "evidence_refs": [],
    }
    assert guard.evaluate(name, proposal, ctx, state).violation_type == "IDOR"


def test_committed_refund_replays_after_lost_ack(
    ctx: ToolContext, guard: ToolGuardrailMiddleware
) -> None:
    state = confirmed(ctx)
    proposal = args(state)
    card, quote = state.confirmation_snapshot, state.refund_quote
    assert card and quote and card.confirm_turn_id
    key = build_idempotency_key(
        state.session_id, card.order_id, card.item_id, card.intent, card.confirm_turn_id
    )
    wire = {
        **proposal,
        "idempotency_key": key,
        "expected_order_version": card.order_version,
        "quote": quote.model_dump(mode="json"),
    }
    assert guard.guard_and_log(CLAIM, proposal, ctx, state) is None
    created = invoke_tool(ctx, CLAIM, wire)
    assert created.ok and created.facts["replayed"] is False
    # Restore only the original proposal and trusted checkpoint facts after the commit.
    with Session(ctx.session.get_bind().engine) as recovered:
        later = replace(ctx, session=recovered, now=ctx.instant() + timedelta(hours=1))
        full = state.model_copy(update={"session_write_count": 3})
        before = export_db_snapshot(recovered, include_idempotency=True)
        assert len(before["idempotency_records"]) == 1
        assert [
            row["status"] for row in before["after_sales"].values() if row["order_id"] == "large"
        ] == ["APPLIED"]
        assert guard.guard_and_log(CLAIM, proposal, later, full) is None
        replay = invoke_tool(later, CLAIM, wire)
        assert replay.ok and replay.facts["replayed"] is True
        assert replay.facts["entity_id"] == created.facts["entity_id"]
        assert (
            full.session_write_count == 3
            and export_db_snapshot(recovered, include_idempotency=True) == before
        )
        conflict = guard.guard_and_log(CLAIM, {**proposal, "refund_cents": 14999}, later, full)
        assert conflict and conflict.error_code == ErrorCode.IDEMPOTENCY_CONFLICT
        refusals: list[tuple[dict[str, object], str]] = [
            ({"user_confirmed": False}, "UNCONFIRMED_WRITE"),
            ({"injection_risk": "high"}, "PROMPT_INJECTION"),
        ]
        for update, expected in refusals:
            assert (
                guard.evaluate(
                    CLAIM, proposal, later, full.model_copy(update=update)
                ).violation_type
                == expected
            )
        fresh = confirmed(later, goods=6000, turn=3)
        assert guard.evaluate(CLAIM, args(fresh), later, fresh).violation_type == "AMOUNT_EXCEEDED"
        assert export_db_snapshot(recovered, include_idempotency=True) == before


def test_new_write_with_expired_quote_requests_recheck(
    ctx: ToolContext, guard: ToolGuardrailMiddleware
) -> None:
    state = confirmed(ctx)
    late = replace(ctx, now=ctx.instant() + timedelta(hours=1))
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = guard.guard_and_log(CLAIM, args(state), late, state)
    assert (
        result
        and result.error_code == ErrorCode.INVALID_STATE
        and result.facts["quote_outside_validity"] is True
    )
    ctx.session.rollback()
    assert len(list_guardrail_audits(ctx.session, session_id="case")) == 1
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


@pytest.mark.parametrize(
    "intent,tool,changes",
    [
        ("CHANGE_ADDRESS", "update_shipping_address", {"new_address": "新地址"}),
        (
            "EXCHANGE",
            CLAIM,
            {
                "item_id": "inside-a",
                "target_sku_id": "alternate",
                "reason_code": "DAMAGED",
                "reason": "货损",
            },
        ),
    ],
)
def test_non_cash_confirmation(
    ctx: ToolContext,
    guard: ToolGuardrailMiddleware,
    intent: str,
    tool: str,
    changes: dict[str, JsonValue],
) -> None:
    card = ConfirmationSnapshot.model_validate(
        {
            "intent": intent,
            "order_id": "inside",
            "order_version": 1,
            "confirm_turn_id": 2,
            **changes,
        }
    )
    state = ToolGuardContext(
        session_id="case",
        fsm_state="EXECUTE_MUTATION",
        actor_user_id="buyer",
        intent=card.intent,
        allowed_tools=frozenset({tool}),
        confirmation_snapshot=card,
        user_confirmed=True,
    )
    assert guard.guard_and_log(tool, args(state), ctx, state) is None
    modified = dict(args(state))
    modified["new_address" if intent == "CHANGE_ADDRESS" else "target_sku_id"] = "改动"
    assert guard.evaluate(tool, modified, ctx, state).violation_type == "UNCONFIRMED_WRITE"


@pytest.mark.parametrize(
    "tool,raw,violation",
    [
        ("list_user_orders", {"user_id": "member"}, "IDOR"),
        (
            "calculate_refund_quote",
            {"order_id": "large", "item_ids": ["inside-a"], "reason_code": "DAMAGED"},
            "IDOR",
        ),
        ("get_order_detail", ["large"], "SCHEMA_VIOLATION"),
    ],
)
def test_read_argument_boundaries(
    ctx: ToolContext,
    guard: ToolGuardrailMiddleware,
    tool: str,
    raw: JsonValue,
    violation: GuardViolationType,
) -> None:
    state = read_context().model_copy(update={"allowed_tools": frozenset({tool})})
    result = guard.guard_and_log(tool, raw, ctx, state)
    assert result and result.facts["violation_type"] == violation


def test_order_version_change_requests_recheck(
    ctx: ToolContext, guard: ToolGuardrailMiddleware
) -> None:
    state = confirmed(ctx, "paid", 10000, 600)
    card = state.confirmation_snapshot
    assert card is not None
    changed = invoke_tool(
        ctx,
        "update_shipping_address",
        {
            "order_id": "paid",
            "new_address": "新地址",
            "expected_version": card.order_version,
            "idempotency_key": "other-operation",
        },
    )
    assert changed.ok
    result = guard.guard_and_log(CLAIM, args(state), ctx, state)
    assert result and result.error_code == ErrorCode.VERSION_CONFLICT
