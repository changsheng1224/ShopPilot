"""Store evaluation QA reports independently of conversation sessions."""

import sqlalchemy as sa

from alembic import op

revision = "0007_eval_qa_reports"
down_revision = "0006_handoff_and_service_tasks"
branch_labels = None
depends_on = None


def upgrade() -> None:
    scores = (
        "factual_faithfulness",
        "policy_compliance",
        "handoff_completeness",
        "continuity",
        "overall_score",
    )
    op.create_table(
        "qa_reports",
        sa.Column("report_id", sa.String(), primary_key=True),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("scenario_id", sa.String(), nullable=False),
        sa.Column("trial_index", sa.Integer(), nullable=False),
        *(sa.Column(score, sa.Double(), nullable=False) for score in scores),
        sa.Column("deterministic_fallback", sa.Boolean(), nullable=False),
        sa.Column("issues_json", sa.JSON(), nullable=False),
        sa.Column("summary", sa.String(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "trial_index >= 0 AND trial_index = CAST(trial_index AS BIGINT)",
            name="ck_trial_index_integer_min",
        ),
        *(
            sa.CheckConstraint(f"{score} BETWEEN 0 AND 1", name=f"ck_qa_reports_{score}")
            for score in scores
        ),
    )
    op.create_index("ix_qa_reports_session_id", "qa_reports", ["session_id"])
    op.create_index("ix_qa_reports_scenario_trial", "qa_reports", ["scenario_id", "trial_index"])


def downgrade() -> None:
    op.drop_table("qa_reports")
