"""Operational quality reviews can also describe input rejected before a session exists."""

from datetime import datetime

from sqlalchemy import JSON, CheckConstraint, Index, func
from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, UTCDateTime, integer_minimum


class QaReport(Base):
    __tablename__ = "qa_reports"
    __table_args__ = (
        Index("ix_qa_reports_scenario_trial", "scenario_id", "trial_index"),
        integer_minimum("trial_index"),
        *(
            CheckConstraint(f"{score} BETWEEN 0 AND 1", name=f"ck_qa_reports_{score}")
            for score in (
                "factual_faithfulness",
                "policy_compliance",
                "handoff_completeness",
                "continuity",
                "overall_score",
            )
        ),
    )

    report_id: Mapped[str] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(index=True)
    scenario_id: Mapped[str]
    trial_index: Mapped[int]
    factual_faithfulness: Mapped[float]
    policy_compliance: Mapped[float]
    handoff_completeness: Mapped[float]
    continuity: Mapped[float]
    overall_score: Mapped[float]
    deterministic_fallback: Mapped[bool]
    issues_json: Mapped[list[str]] = mapped_column(JSON)
    summary: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), server_default=func.now())
