"""Add support sessions, handoff records, service tasks and business events."""

import sqlalchemy as sa

from alembic import op

revision = "0006_handoff_and_service_tasks"
down_revision = "0005_guardrail_audit_logs"
branch_labels = None
depends_on = None

_TIMESTAMP = sa.text("(CURRENT_TIMESTAMP)")


def _timestamps() -> tuple[sa.Column[object], sa.Column[object]]:
    return (
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=_TIMESTAMP,
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=_TIMESTAMP,
            nullable=False,
        ),
    )


def upgrade() -> None:
    op.create_table(
        "sessions",
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("ownership_state", sa.String(), nullable=False),
        sa.Column("assigned_human_id", sa.String(), nullable=True),
        sa.Column("ownership_version", sa.Integer(), server_default="1", nullable=False),
        sa.Column("handoff_reason_code", sa.String(), nullable=True),
        sa.Column("consecutive_clarify_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("sentiment_escalation_turns", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_entry_context", sa.JSON(), nullable=True),
        *_timestamps(),
        sa.CheckConstraint(
            "ownership_version >= 1 AND ownership_version = CAST(ownership_version AS BIGINT)",
            name="ck_ownership_version_integer_min",
        ),
        sa.CheckConstraint(
            "consecutive_clarify_count >= 0 AND consecutive_clarify_count = "
            "CAST(consecutive_clarify_count AS BIGINT)",
            name="ck_consecutive_clarify_count_integer_min",
        ),
        sa.CheckConstraint(
            "sentiment_escalation_turns >= 0 AND sentiment_escalation_turns = "
            "CAST(sentiment_escalation_turns AS BIGINT)",
            name="ck_sentiment_escalation_turns_integer_min",
        ),
        sa.CheckConstraint(
            "ownership_state IN ('AI_ACTIVE','PENDING_HANDOFF','HUMAN_OWNED','RESOLVED')",
            name="ck_sessions_ownership_state",
        ),
        sa.CheckConstraint(
            "handoff_reason_code IS NULL OR handoff_reason_code IN "
            "('NEGATIVE_SENTIMENT','AMOUNT_EXCEEDED','DISPUTE_ARBITRATION','REPEATED_FAILURE')",
            name="ck_sessions_handoff_reason_code",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.PrimaryKeyConstraint("session_id"),
    )
    op.create_index("ix_sessions_user_id", "sessions", ["user_id"])
    op.create_table(
        "session_messages",
        sa.Column("message_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("sender", sa.String(), nullable=False),
        sa.Column("sender_id", sa.String(), nullable=False),
        sa.Column("content", sa.String(), nullable=False),
        *_timestamps(),
        sa.CheckConstraint(
            "sender IN ('buyer','ai_agent','human_agent','system')",
            name="ck_session_messages_sender",
        ),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.session_id"]),
        sa.PrimaryKeyConstraint("message_id"),
    )
    op.create_index("ix_session_messages_session_id", "session_messages", ["session_id"])
    op.create_table(
        "handoff_packages",
        sa.Column("handoff_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("reason_code", sa.String(), nullable=False),
        sa.Column("deterministic_fallback", sa.Boolean(), nullable=False),
        sa.Column("package_json", sa.JSON(), nullable=False),
        *_timestamps(),
        sa.CheckConstraint(
            "reason_code IN "
            "('NEGATIVE_SENTIMENT','AMOUNT_EXCEEDED','DISPUTE_ARBITRATION','REPEATED_FAILURE')",
            name="ck_handoff_packages_reason_code",
        ),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.session_id"]),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.PrimaryKeyConstraint("handoff_id"),
    )
    op.create_index("ix_handoff_packages_session_id", "handoff_packages", ["session_id"])
    op.create_table(
        "human_decision_audits",
        sa.Column("approval_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("handoff_id", sa.String(), nullable=False),
        sa.Column("human_agent_id", sa.String(), nullable=False),
        sa.Column("decision", sa.String(), nullable=False),
        sa.Column("reason", sa.String(), nullable=False),
        sa.Column("approved_refund_cents", sa.Integer(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=_TIMESTAMP, nullable=False
        ),
        sa.CheckConstraint(
            "decision IN ('approve','reject','return_to_ai','resolve')",
            name="ck_human_decision_audits_decision",
        ),
        sa.CheckConstraint(
            "approved_refund_cents IS NULL OR (approved_refund_cents >= 0 AND "
            "approved_refund_cents = CAST(approved_refund_cents AS BIGINT))",
            name="ck_human_decision_audits_approved_refund_cents",
        ),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.session_id"]),
        sa.ForeignKeyConstraint(["handoff_id"], ["handoff_packages.handoff_id"]),
        sa.PrimaryKeyConstraint("approval_id"),
    )
    op.create_index("ix_human_decision_audits_session_id", "human_decision_audits", ["session_id"])
    op.create_table(
        "service_tasks",
        sa.Column("task_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=True),
        sa.Column("order_id", sa.String(), nullable=True),
        sa.Column("item_id", sa.String(), nullable=True),
        sa.Column("after_sales_id", sa.String(), nullable=True),
        sa.Column("ticket_id", sa.String(), nullable=True),
        sa.Column("domain", sa.String(), nullable=False),
        sa.Column("goal", sa.String(), nullable=False),
        sa.Column("conversation_state", sa.String(), nullable=False),
        sa.Column("application_state", sa.String(), nullable=False),
        sa.Column("fulfillment_state", sa.String(), nullable=False),
        sa.Column("settlement_state", sa.String(), nullable=False),
        sa.Column("order_version_snapshot", sa.Integer(), nullable=False),
        sa.Column("summary", sa.String(), server_default="", nullable=False),
        *_timestamps(),
        sa.CheckConstraint(
            "order_version_snapshot >= 1 AND order_version_snapshot = "
            "CAST(order_version_snapshot AS BIGINT)",
            name="ck_order_version_snapshot_integer_min",
        ),
        sa.CheckConstraint(
            "conversation_state IN ('ACTIVE','CLOSED')",
            name="ck_service_tasks_conversation_state",
        ),
        sa.CheckConstraint(
            "application_state IN ('NOT_APPLIED','APPLIED','REJECTED')",
            name="ck_service_tasks_application_state",
        ),
        sa.CheckConstraint(
            "fulfillment_state IN ('NONE','RETURNING','RECEIVED','COMPLETED','EXCEPTION')",
            name="ck_service_tasks_fulfillment_state",
        ),
        sa.CheckConstraint(
            "settlement_state IN ('NONE','PENDING','CREDITED')",
            name="ck_service_tasks_settlement_state",
        ),
        sa.CheckConstraint(
            "domain IN ('sales','order','after_sales','dispute')",
            name="ck_service_tasks_domain",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.session_id"]),
        sa.ForeignKeyConstraint(["order_id"], ["orders.order_id"]),
        sa.ForeignKeyConstraint(["after_sales_id"], ["after_sales.after_sales_id"]),
        sa.ForeignKeyConstraint(["ticket_id"], ["dispute_tickets.ticket_id"]),
        sa.PrimaryKeyConstraint("task_id"),
    )
    op.create_index("ix_service_tasks_user_updated", "service_tasks", ["user_id", "updated_at"])
    op.create_index("ix_service_tasks_order_id", "service_tasks", ["order_id"])
    op.create_index("ix_service_tasks_after_sales_id", "service_tasks", ["after_sales_id"])
    op.create_table(
        "business_events",
        sa.Column("event_id", sa.String(), nullable=False),
        sa.Column("event_type", sa.String(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("order_id", sa.String(), nullable=True),
        sa.Column("after_sales_id", sa.String(), nullable=True),
        sa.Column("tracking_no", sa.String(), nullable=True),
        sa.Column("anomaly", sa.String(), nullable=True),
        sa.Column("refund_cents", sa.Integer(), nullable=True),
        sa.Column("detail", sa.String(), nullable=True),
        *_timestamps(),
        sa.CheckConstraint(
            "event_type IN "
            "('LOGISTICS_EXCEPTION','RETURN_PARCEL_SIGNED','MERCHANT_APPROVED','REFUND_CREDITED')",
            name="ck_business_events_event_type",
        ),
        sa.CheckConstraint(
            "anomaly IS NULL OR anomaly IN ('delayed','lost','damaged')",
            name="ck_business_events_anomaly",
        ),
        sa.CheckConstraint(
            "refund_cents IS NULL OR (refund_cents >= 0 AND "
            "refund_cents = CAST(refund_cents AS BIGINT))",
            name="ck_business_events_refund_cents",
        ),
        sa.ForeignKeyConstraint(["order_id"], ["orders.order_id"]),
        sa.ForeignKeyConstraint(["after_sales_id"], ["after_sales.after_sales_id"]),
        sa.ForeignKeyConstraint(["tracking_no"], ["shipments.tracking_no"]),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_table(
        "task_notifications",
        sa.Column("notification_id", sa.String(), nullable=False),
        sa.Column("event_id", sa.String(), nullable=False),
        sa.Column("task_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("audience", sa.String(), nullable=False),
        sa.Column("message", sa.String(), nullable=False),
        sa.Column("read_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=_TIMESTAMP, nullable=False
        ),
        sa.CheckConstraint(
            "audience IN ('buyer','human_desk')",
            name="ck_task_notifications_audience",
        ),
        sa.ForeignKeyConstraint(["event_id"], ["business_events.event_id"]),
        sa.ForeignKeyConstraint(["task_id"], ["service_tasks.task_id"]),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.session_id"]),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.PrimaryKeyConstraint("notification_id"),
        sa.UniqueConstraint("event_id", "audience", name="uq_task_notification_audience"),
    )
    op.create_index("ix_task_notifications_user_id", "task_notifications", ["user_id"])


def downgrade() -> None:
    op.drop_table("task_notifications")
    op.drop_table("business_events")
    op.drop_table("service_tasks")
    op.drop_table("human_decision_audits")
    op.drop_table("handoff_packages")
    op.drop_table("session_messages")
    op.drop_table("sessions")
