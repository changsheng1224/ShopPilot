"""Support sessions, buyer and desk messages, handoff packages and approval audits."""

from datetime import datetime

from sqlalchemy import JSON, CheckConstraint, ForeignKey, Index, func
from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, Timestamps, UTCDateTime, integer_minimum

_NULLABLE_CENTS = (
    "{column} IS NULL OR ({column} >= 0 AND {column} = CAST({column} AS BIGINT))"
)


class SupportSession(Timestamps, Base):
    __tablename__ = "sessions"
    __table_args__ = (
        integer_minimum("ownership_version", 1),
        integer_minimum("consecutive_clarify_count"),
        integer_minimum("sentiment_escalation_turns"),
        CheckConstraint(
            "ownership_state IN ('AI_ACTIVE','PENDING_HANDOFF','HUMAN_OWNED','RESOLVED')",
            name="ck_sessions_ownership_state",
        ),
        CheckConstraint(
            "handoff_reason_code IS NULL OR handoff_reason_code IN "
            "('NEGATIVE_SENTIMENT','AMOUNT_EXCEEDED','DISPUTE_ARBITRATION','REPEATED_FAILURE')",
            name="ck_sessions_handoff_reason_code",
        ),
        Index("ix_sessions_user_id", "user_id"),
    )

    session_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    ownership_state: Mapped[str]
    assigned_human_id: Mapped[str | None]
    ownership_version: Mapped[int] = mapped_column(server_default="1")
    handoff_reason_code: Mapped[str | None]
    consecutive_clarify_count: Mapped[int] = mapped_column(server_default="0")
    sentiment_escalation_turns: Mapped[int] = mapped_column(server_default="0")
    last_entry_context: Mapped[dict[str, object] | None] = mapped_column(JSON)


class SessionMessage(Timestamps, Base):
    __tablename__ = "session_messages"
    __table_args__ = (
        CheckConstraint(
            "sender IN ('buyer','ai_agent','human_agent','system')",
            name="ck_session_messages_sender",
        ),
        Index("ix_session_messages_session_id", "session_id"),
    )

    message_id: Mapped[str] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.session_id"))
    sender: Mapped[str]
    sender_id: Mapped[str]
    content: Mapped[str]


class HandoffPackageRecord(Timestamps, Base):
    __tablename__ = "handoff_packages"
    __table_args__ = (
        CheckConstraint(
            "reason_code IN "
            "('NEGATIVE_SENTIMENT','AMOUNT_EXCEEDED','DISPUTE_ARBITRATION','REPEATED_FAILURE')",
            name="ck_handoff_packages_reason_code",
        ),
        Index("ix_handoff_packages_session_id", "session_id"),
    )

    handoff_id: Mapped[str] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.session_id"))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    reason_code: Mapped[str]
    deterministic_fallback: Mapped[bool]
    package_json: Mapped[dict[str, object]] = mapped_column(JSON)


class HumanDecisionAudit(Base):
    __tablename__ = "human_decision_audits"
    __table_args__ = (
        CheckConstraint(
            "decision IN ('approve','reject','return_to_ai','resolve')",
            name="ck_human_decision_audits_decision",
        ),
        CheckConstraint(
            _NULLABLE_CENTS.format(column="approved_refund_cents"),
            name="ck_human_decision_audits_approved_refund_cents",
        ),
        Index("ix_human_decision_audits_session_id", "session_id"),
    )

    approval_id: Mapped[str] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.session_id"))
    handoff_id: Mapped[str] = mapped_column(ForeignKey("handoff_packages.handoff_id"))
    human_agent_id: Mapped[str]
    decision: Mapped[str]
    reason: Mapped[str]
    approved_refund_cents: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), server_default=func.now())
