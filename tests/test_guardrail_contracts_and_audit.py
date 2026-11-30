"""Contract and persistence boundaries shared by the V04 guards."""

import json
from contextlib import ExitStack
from datetime import UTC, datetime

import pytest
from pydantic import JsonValue, ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.dto import AfterSalesDTO
from shoppilot.contracts.fsm import ConfirmationSnapshot
from shoppilot.contracts.guardrail import GuardrailDecision, OutputFactContext
from shoppilot.contracts.policy import RefundBreakdownLine, RefundQuote
from shoppilot.db.models import User
from shoppilot.db.seeder import demo_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import compute_db_state_hash, export_db_snapshot
from shoppilot.guardrails.audit import list_guardrail_audits, record_guardrail_audit


@pytest.mark.parametrize(
    "patch",
    [
        {"allowed": True},
        {"rule_id": None},
        {"violation_type": None},
        {"extra": True},
        {"latency_ms": -0.01},
        {"latency_ms": float("nan")},
        {"latency_ms": float("inf")},
    ],
)
def test_invalid_decision_cannot_cross_guard_boundary(patch: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GuardrailDecision.model_validate(
            {
                "layer": "output",
                "allowed": False,
                "rule_id": "amount",
                "violation_type": "AMOUNT_MISMATCH",
                "latency_ms": 0.25,
                **patch,
            }
        )


def test_allowed_amounts_use_selected_line_quote_and_confirmed_amounts() -> None:
    now = datetime.now(UTC)
    quote = RefundQuote(
        order_id="order",
        order_version=1,
        item_ids=("item",),
        reason_code="DAMAGED",
        max_refundable_cents=1000,
        shipping_refund_cents=60,
        has_freight_insurance=False,
        return_shipping_payer="merchant",
        quoted_at=now,
        expires_at=now,
        quote_hash="quote",
        breakdown=(
            RefundBreakdownLine(kind="item_base", label="paid", item_id="item", amount_cents=1400),
            RefundBreakdownLine(kind="item_base", label="paid", item_id="other", amount_cents=2100),
            RefundBreakdownLine(
                kind="already_refunded", label="past", item_id="item", amount_cents=400
            ),
        ),
    )
    card = ConfirmationSnapshot(
        intent="RETURN_REFUND",
        order_id="order",
        order_version=1,
        item_id="item",
        reason="broken",
        reason_code="DAMAGED",
        refund_cents=750,
        shipping_refund_cents=50,
        quote_hash="quote",
    )
    facts = OutputFactContext(
        fsm_state="AWAITING_USER_CONFIRM",
        intent=card.intent,
        refund_quote=quote,
        confirmation_snapshot=card,
    )
    assert facts.allowed_amounts_cents == (50, 60, 750, 800, 1000, 1060, 1400)
    with pytest.raises(ValidationError):
        OutputFactContext.model_validate(
            {**facts.model_dump(exclude_computed_fields=True), "allowed_amounts_cents": [9900]}
        )
    with pytest.raises(ValidationError, match="confirmed claim"):
        OutputFactContext.model_validate(
            {
                **facts.model_dump(exclude_computed_fields=True),
                "refund_quote": quote.model_copy(update={"order_version": 2}),
            }
        )
    assert OutputFactContext(fsm_state="INIT").allowed_amounts_cents == ()
    assert OutputFactContext(
        fsm_state="CHECK_ELIGIBILITY", intent="EXCHANGE"
    ).allowed_amounts_cents == (0,)


def test_receipt_amounts_require_the_corresponding_business_record() -> None:
    receipt = MutationResult(
        ok=True,
        idempotency_key="key",
        replayed=True,
        entity_type="after_sales",
        entity_id="claim",
        new_version=1,
    )
    args = {"fsm_state": "SETTLED", "intent": "REFUND_ONLY", "mutation_receipt": receipt}
    assert OutputFactContext.model_validate(args).allowed_amounts_cents == ()
    claim = AfterSalesDTO(
        after_sales_id="claim",
        order_id="order",
        item_id="item",
        after_sales_type="REFUND_ONLY",
        refund_cents=330,
        shipping_refund_cents=20,
        status="APPLIED",
        version=1,
    )
    facts = OutputFactContext.model_validate({**args, "after_sales": claim})
    assert facts.allowed_amounts_cents == (20, 330, 350)
    with pytest.raises(ValidationError):
        OutputFactContext.model_validate(
            {**args, "after_sales": claim.model_copy(update={"after_sales_id": "other"})}
        )


@pytest.mark.parametrize("bind_connection", [False, True], ids=["engine", "connection"])
def test_wal_audit_survives_business_rollback(db_session: Session, bind_connection: bool) -> None:
    engine = db_session.get_bind().engine
    decision = GuardrailDecision(
        layer="tool",
        allowed=False,
        rule_id="ownership",
        violation_type="IDOR",
        latency_ms=0.125,
        fallback_action="safe_template",
    )
    with ExitStack() as stack:
        bind = stack.enter_context(engine.connect()) if bind_connection else engine
        business = stack.enter_context(Session(bind))
        before = export_db_snapshot(business, include_idempotency=True)
        business.add(User(user_id="pending", name="Temporary", vip_level="regular"))
        audit = record_guardrail_audit(
            business, session_id="first", decision=decision, blocked_content="sensitive buyer text"
        )
        with Session(engine) as reader:
            assert list_guardrail_audits(reader, session_id="first") == [audit]
            assert reader.get(User, "pending") is None
            assert export_db_snapshot(reader, include_idempotency=True) == before
            assert audit.latency_ms == 0.125 and audit.created_at.utcoffset() == UTC.utcoffset(None)
        # The caller's existing WAL read transaction still sees its original snapshot.
        with business.no_autoflush:
            assert list_guardrail_audits(business, session_id="first") == []
        business.rollback()
        assert list_guardrail_audits(business, session_id="first") == [audit]
        assert business.get(User, "pending") is None


def test_single_connection_cannot_commit_callers_write(db_session: Session) -> None:
    engine = create_engine(db_session.get_bind().engine.url, poolclass=StaticPool)
    decision = GuardrailDecision(
        layer="tool", allowed=False, rule_id="ownership", violation_type="IDOR", latency_ms=0.1
    )
    try:
        with Session(engine) as caller:
            caller.add(User(user_id="pending", name="Temporary", vip_level="regular"))
            caller.flush()
            with pytest.raises(ValueError, match="independent database connections"):
                record_guardrail_audit(
                    caller, session_id="a", decision=decision, blocked_content="x"
                )
            caller.rollback()
        assert db_session.get(User, "pending") is None
    finally:
        engine.dispose()


def test_audit_fingerprints_session_filter_snapshot_and_seed_reset(db_session: Session) -> None:
    decision = GuardrailDecision(
        layer="input",
        allowed=False,
        rule_id="injection",
        violation_type="PROMPT_INJECTION",
        latency_ms=0.5,
    )
    seed = reset_and_load_seed(db_session, demo_seed_path(), Settings(env="test"))
    secret = "fixture-private-key" * 500
    payload: dict[str, JsonValue] = {"private_field": secret, "message": "买家"}

    def record(key: str, value: str | dict[str, JsonValue]) -> str:
        return record_guardrail_audit(
            db_session, session_id=key, decision=decision, blocked_content=value
        ).blocked_content_summary.sha256

    first = record("a", payload)
    assert record("a", dict(reversed(payload.items()))) == first
    assert record("b", {**payload, "private_field": secret + "x"}) != first
    record("b", {"invalid_amount": float("nan")})
    rows = list_guardrail_audits(db_session, session_id="a")
    assert len(rows) == 2 and rows[0].audit_id < rows[1].audit_id
    summary = rows[0].blocked_content_summary
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert summary.content_type == "object" and summary.byte_length == len(encoded)
    snapshot = export_db_snapshot(db_session, include_audit=True)
    stored = snapshot["guardrail_audit_logs"][str(rows[0].audit_id)]["blocked_content_summary"]
    assert stored == {"content_type": "object", "byte_length": len(encoded), "sha256": first}
    assert "private" not in json.dumps(snapshot["guardrail_audit_logs"])
    assert compute_db_state_hash(export_db_snapshot(db_session)) == seed.db_state_hash
    db_session.rollback()
    record_reset = reset_and_load_seed(db_session, demo_seed_path(), Settings(env="test"))
    assert record_reset.db_state_hash == seed.db_state_hash
    assert export_db_snapshot(db_session, include_audit=True)["guardrail_audit_logs"] == {}
