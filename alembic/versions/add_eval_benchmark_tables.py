"""Persist isolated benchmark runs and their trial outcomes."""

import sqlalchemy as sa

from alembic import op

revision = "0008_eval_benchmark_runs"
down_revision = "0007_eval_qa_reports"
branch_labels = None
depends_on = None


def _integer_minimum(column: str, minimum: int = 0) -> sa.CheckConstraint:
    return sa.CheckConstraint(
        f"{column} >= {minimum} AND {column} = CAST({column} AS BIGINT)",
        name=f"ck_{column}_integer_min",
    )


def upgrade() -> None:
    op.create_table(
        "eval_batch_runs",
        sa.Column("run_id", sa.String(), primary_key=True),
        sa.Column("system_name", sa.String(), nullable=False),
        sa.Column("model_id", sa.String(), nullable=False),
        sa.Column("offline", sa.Boolean(), nullable=False),
        sa.Column("temperature", sa.Double(), nullable=True),
        sa.Column("simulator_model", sa.String(), nullable=False),
        sa.Column("dataset_version", sa.String(), nullable=False),
        sa.Column("dataset_path", sa.String(), nullable=False),
        sa.Column("trials_per_scenario", sa.Integer(), nullable=False),
        sa.Column("concurrency", sa.Integer(), nullable=False),
        sa.Column("budget_usd", sa.Double(), nullable=True),
        sa.Column("spent_usd", sa.Double(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("config_json", sa.JSON(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.UniqueConstraint("run_id", "system_name", name="uq_eval_run_system"),
        _integer_minimum("trials_per_scenario", 1),
        _integer_minimum("concurrency", 1),
        sa.CheckConstraint(
            "system_name IN ('shoppilot', 'single_agent_react')",
            name="ck_eval_batch_system",
        ),
        sa.CheckConstraint(
            "status IN ('running', 'completed', 'paused_budget', 'failed')",
            name="ck_eval_batch_status",
        ),
        sa.CheckConstraint(
            "spent_usd >= 0 AND (budget_usd IS NULL OR budget_usd >= 0)",
            name="ck_eval_batch_budget",
        ),
        sa.CheckConstraint(
            "(offline AND temperature IS NULL AND simulator_model = 'scripted') "
            "OR (NOT offline AND temperature IS NOT NULL AND temperature BETWEEN "
            "0 AND 2)",
            name="ck_eval_batch_sampling",
        ),
    )
    op.create_table(
        "eval_trial_records",
        sa.Column("trial_record_id", sa.String(), primary_key=True),
        sa.Column("run_id", sa.String(), nullable=False),
        sa.Column("system_name", sa.String(), nullable=False),
        sa.Column("scenario_id", sa.String(), nullable=False),
        sa.Column("trial_index", sa.Integer(), nullable=False),
        sa.Column("category", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("objective_verdict", sa.String(), nullable=True),
        sa.Column("infra_error", sa.String(), nullable=True),
        sa.Column("skip_reason", sa.String(), nullable=True),
        sa.Column("cost_usd", sa.Double(), nullable=True),
        sa.Column("spent_usd", sa.Double(), nullable=False, server_default="0"),
        sa.Column("has_unknown_cost", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("result_json", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("trace_path", sa.String(), nullable=True),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(
            ["run_id", "system_name"], ["eval_batch_runs.run_id", "eval_batch_runs.system_name"]
        ),
        sa.UniqueConstraint(
            "run_id", "system_name", "scenario_id", "trial_index", name="uq_eval_trial_identity"
        ),
        _integer_minimum("trial_index"),
        _integer_minimum("attempt_count"),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'infra_error', 'skipped')",
            name="ck_eval_trial_status",
        ),
        sa.CheckConstraint(
            "spent_usd >= 0 AND (cost_usd IS NULL OR cost_usd >= 0)",
            name="ck_eval_trial_cost",
        ),
        sa.CheckConstraint(
            "(status = 'completed' AND result_json IS NOT NULL AND "
            "objective_verdict IS NOT NULL AND objective_verdict IN ('pass', "
            "'fail_db_mismatch', 'fail_policy_violation', "
            "'fail_unnecessary_handoff')) OR (status <> 'completed' AND "
            "objective_verdict IS NULL)",
            name="ck_eval_trial_outcome",
        ),
        sa.CheckConstraint(
            "(status = 'infra_error') = (infra_error IS NOT NULL)",
            name="ck_eval_trial_error",
        ),
        sa.CheckConstraint(
            "(status = 'skipped') = (skip_reason IS NOT NULL)", name="ck_eval_trial_skip"
        ),
    )
    op.create_index("ix_eval_trials_run_status", "eval_trial_records", ["run_id", "status"])


def downgrade() -> None:
    op.drop_table("eval_trial_records")
    op.drop_table("eval_batch_runs")
