"""Durable records of blocked guardrail decisions."""

from datetime import datetime

from sqlalchemy import JSON, CheckConstraint, Float, func
from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, UTCDateTime


class GuardrailAuditLog(Base):
    __tablename__ = "guardrail_audit_logs"
    __table_args__ = (
        CheckConstraint(
            "latency_ms BETWEEN 0 AND 1.7976931348623157e308", name="ck_guardrail_latency_ms"
        ),
    )

    audit_id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(index=True)
    guard_layer: Mapped[str]
    rule_id: Mapped[str]
    violation_type: Mapped[str]
    blocked_content_summary: Mapped[dict[str, object]] = mapped_column(JSON)
    fallback_action: Mapped[str]
    latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), server_default=func.now())
