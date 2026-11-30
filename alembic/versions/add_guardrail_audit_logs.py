"""Store guardrail audit records independently of business writes."""

import sqlalchemy as sa

from alembic import op

revision = "0005_guardrail_audit_logs"
down_revision = "0004_full_line_refunds"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "guardrail_audit_logs",
        sa.Column("audit_id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("guard_layer", sa.String(), nullable=False),
        sa.Column("rule_id", sa.String(), nullable=False),
        sa.Column("violation_type", sa.String(), nullable=False),
        sa.Column("blocked_content_summary", sa.JSON(), nullable=False),
        sa.Column("fallback_action", sa.String(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "latency_ms BETWEEN 0 AND 1.7976931348623157e308", name="ck_guardrail_latency_ms"
        ),
    )
    op.create_index("ix_guardrail_audit_logs_session_id", "guardrail_audit_logs", ["session_id"])


def downgrade() -> None:
    op.drop_table("guardrail_audit_logs")
