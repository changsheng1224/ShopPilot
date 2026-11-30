"""Record blocked decisions in a short transaction on the commerce database."""

import hashlib
import json

from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.pool import SingletonThreadPool, StaticPool

from shoppilot.contracts.guardrail import (
    BlockedContentSummary,
    GuardrailAuditRecord,
    GuardrailDecision,
)
from shoppilot.db.models import GuardrailAuditLog
from shoppilot.db.session import SessionLocal


def record_guardrail_audit(
    session: Session,
    *,
    session_id: str,
    decision: GuardrailDecision,
    blocked_content: str | dict[str, JsonValue],
) -> GuardrailAuditRecord:
    if decision.allowed or decision.rule_id is None or decision.violation_type is None:
        raise ValueError("Only blocked decisions can be recorded as violations.")
    content = (
        blocked_content
        if isinstance(blocked_content, str)
        else json.dumps(
            blocked_content,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            # Rejected NaN/Infinity arguments still need a deterministic audit fingerprint.
            allow_nan=True,
        )
    ).encode("utf-8")
    summary = BlockedContentSummary(
        content_type="text" if isinstance(blocked_content, str) else "object",
        byte_length=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )
    # Engine and Connection both expose .engine; binding the caller's Connection
    # would enlist the audit in its open business transaction.
    engine = session.get_bind().engine
    if isinstance(engine.pool, (StaticPool, SingletonThreadPool)):
        raise ValueError("Audit storage requires independent database connections.")
    with SessionLocal(bind=engine) as audit, audit.begin():
        row = GuardrailAuditLog(
            session_id=session_id,
            guard_layer=decision.layer,
            rule_id=decision.rule_id,
            violation_type=decision.violation_type,
            fallback_action=decision.fallback_action,
            latency_ms=decision.latency_ms,
            blocked_content_summary=summary.model_dump(),
        )
        audit.add(row)
        audit.flush()
        return GuardrailAuditRecord.model_validate(row)


def list_guardrail_audits(session: Session, *, session_id: str) -> list[GuardrailAuditRecord]:
    statement = (
        select(GuardrailAuditLog)
        .where(GuardrailAuditLog.session_id == session_id)
        .order_by(GuardrailAuditLog.audit_id)
    )
    return [GuardrailAuditRecord.model_validate(row) for row in session.scalars(statement)]
