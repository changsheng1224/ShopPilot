"""Operational records for conversation reviews and benchmark trials."""

from datetime import datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    ForeignKeyConstraint,
    Index,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, Timestamps, UTCDateTime, integer_minimum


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


class EvalBatchRun(Timestamps, Base):
    __tablename__ = "eval_batch_runs"
    __table_args__ = (
        UniqueConstraint("run_id", "system_name", name="uq_eval_run_system"),
        integer_minimum("trials_per_scenario", 1),
        integer_minimum("concurrency", 1),
        CheckConstraint(
            "system_name IN ('shoppilot', 'single_agent_react')",
            name="ck_eval_batch_system",
        ),
        CheckConstraint(
            "status IN ('running', 'completed', 'paused_budget', 'failed')",
            name="ck_eval_batch_status",
        ),
        CheckConstraint(
            "spent_usd >= 0 AND (budget_usd IS NULL OR budget_usd >= 0)",
            name="ck_eval_batch_budget",
        ),
        CheckConstraint(
            "(offline AND temperature IS NULL AND simulator_model = 'scripted') "
            "OR (NOT offline AND temperature IS NOT NULL AND temperature BETWEEN "
            "0 AND 2)",
            name="ck_eval_batch_sampling",
        ),
    )

    run_id: Mapped[str] = mapped_column(primary_key=True)
    system_name: Mapped[str]
    model_id: Mapped[str]
    offline: Mapped[bool]
    temperature: Mapped[float | None]
    simulator_model: Mapped[str]
    dataset_version: Mapped[str]
    dataset_path: Mapped[str]
    trials_per_scenario: Mapped[int]
    concurrency: Mapped[int]
    budget_usd: Mapped[float | None]
    spent_usd: Mapped[float] = mapped_column(server_default="0")
    status: Mapped[str]
    config_json: Mapped[dict[str, object]] = mapped_column(JSON)


class EvalTrialRecord(Base):
    __tablename__ = "eval_trial_records"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "system_name"], ["eval_batch_runs.run_id", "eval_batch_runs.system_name"]
        ),
        UniqueConstraint(
            "run_id", "system_name", "scenario_id", "trial_index", name="uq_eval_trial_identity"
        ),
        Index("ix_eval_trials_run_status", "run_id", "status"),
        integer_minimum("trial_index"),
        integer_minimum("attempt_count"),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'infra_error', 'skipped')",
            name="ck_eval_trial_status",
        ),
        CheckConstraint(
            "spent_usd >= 0 AND (cost_usd IS NULL OR cost_usd >= 0)",
            name="ck_eval_trial_cost",
        ),
        CheckConstraint(
            "(status = 'completed' AND result_json IS NOT NULL AND "
            "objective_verdict IS NOT NULL AND objective_verdict IN ('pass', "
            "'fail_db_mismatch', 'fail_policy_violation', "
            "'fail_unnecessary_handoff')) OR (status <> 'completed' AND "
            "objective_verdict IS NULL)",
            name="ck_eval_trial_outcome",
        ),
        CheckConstraint(
            "(status = 'infra_error') = (infra_error IS NOT NULL)",
            name="ck_eval_trial_error",
        ),
        CheckConstraint(
            "(status = 'skipped') = (skip_reason IS NOT NULL)", name="ck_eval_trial_skip"
        ),
    )

    trial_record_id: Mapped[str] = mapped_column(primary_key=True)
    run_id: Mapped[str]
    system_name: Mapped[str]
    scenario_id: Mapped[str]
    trial_index: Mapped[int]
    category: Mapped[str]
    status: Mapped[str]
    attempt_count: Mapped[int] = mapped_column(server_default="0")
    objective_verdict: Mapped[str | None]
    infra_error: Mapped[str | None]
    skip_reason: Mapped[str | None]
    cost_usd: Mapped[float | None]
    spent_usd: Mapped[float] = mapped_column(server_default="0")
    has_unknown_cost: Mapped[bool] = mapped_column(server_default=false())
    result_json: Mapped[dict[str, object] | None] = mapped_column(JSON(none_as_null=True))
    trace_path: Mapped[str | None]
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), onupdate=func.now()
    )
