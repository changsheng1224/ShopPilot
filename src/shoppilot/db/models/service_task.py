"""Long-running service tasks, inbound business events and progress notifications."""

from datetime import datetime

from sqlalchemy import CheckConstraint, ForeignKey, Index, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, Timestamps, UTCDateTime, integer_minimum

_NULLABLE_CENTS = (
    "{column} IS NULL OR ({column} >= 0 AND {column} = CAST({column} AS BIGINT))"
)


class ServiceTask(Timestamps, Base):
    __tablename__ = "service_tasks"
    __table_args__ = (
        integer_minimum("order_version_snapshot", 1),
        CheckConstraint(
            "conversation_state IN ('ACTIVE','CLOSED')",
            name="ck_service_tasks_conversation_state",
        ),
        CheckConstraint(
            "application_state IN ('NOT_APPLIED','APPLIED','REJECTED')",
            name="ck_service_tasks_application_state",
        ),
        CheckConstraint(
            "fulfillment_state IN ('NONE','RETURNING','RECEIVED','COMPLETED','EXCEPTION')",
            name="ck_service_tasks_fulfillment_state",
        ),
        CheckConstraint(
            "settlement_state IN ('NONE','PENDING','CREDITED')",
            name="ck_service_tasks_settlement_state",
        ),
        CheckConstraint(
            "domain IN ('sales','order','after_sales','dispute')",
            name="ck_service_tasks_domain",
        ),
        Index("ix_service_tasks_user_updated", "user_id", "updated_at"),
        Index("ix_service_tasks_order_id", "order_id"),
        Index("ix_service_tasks_after_sales_id", "after_sales_id"),
    )

    task_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    session_id: Mapped[str | None] = mapped_column(ForeignKey("sessions.session_id"))
    order_id: Mapped[str | None] = mapped_column(ForeignKey("orders.order_id"))
    item_id: Mapped[str | None]
    after_sales_id: Mapped[str | None] = mapped_column(ForeignKey("after_sales.after_sales_id"))
    ticket_id: Mapped[str | None] = mapped_column(ForeignKey("dispute_tickets.ticket_id"))
    domain: Mapped[str]
    goal: Mapped[str]
    conversation_state: Mapped[str]
    application_state: Mapped[str]
    fulfillment_state: Mapped[str]
    settlement_state: Mapped[str]
    order_version_snapshot: Mapped[int]
    summary: Mapped[str] = mapped_column(server_default="")


class BusinessEventRecord(Timestamps, Base):
    __tablename__ = "business_events"
    __table_args__ = (
        CheckConstraint(
            "event_type IN "
            "('LOGISTICS_EXCEPTION','RETURN_PARCEL_SIGNED','MERCHANT_APPROVED','REFUND_CREDITED')",
            name="ck_business_events_event_type",
        ),
        CheckConstraint(
            "anomaly IS NULL OR anomaly IN ('delayed','lost','damaged')",
            name="ck_business_events_anomaly",
        ),
        CheckConstraint(
            _NULLABLE_CENTS.format(column="refund_cents"),
            name="ck_business_events_refund_cents",
        ),
    )

    event_id: Mapped[str] = mapped_column(primary_key=True)
    event_type: Mapped[str]
    occurred_at: Mapped[datetime] = mapped_column(UTCDateTime())
    order_id: Mapped[str | None] = mapped_column(ForeignKey("orders.order_id"))
    after_sales_id: Mapped[str | None] = mapped_column(ForeignKey("after_sales.after_sales_id"))
    tracking_no: Mapped[str | None] = mapped_column(ForeignKey("shipments.tracking_no"))
    anomaly: Mapped[str | None]
    refund_cents: Mapped[int | None]
    detail: Mapped[str | None]


class TaskNotification(Base):
    __tablename__ = "task_notifications"
    __table_args__ = (
        UniqueConstraint("event_id", "audience", name="uq_task_notification_audience"),
        CheckConstraint(
            "audience IN ('buyer','human_desk')",
            name="ck_task_notifications_audience",
        ),
        Index("ix_task_notifications_user_id", "user_id"),
    )

    notification_id: Mapped[str] = mapped_column(primary_key=True)
    event_id: Mapped[str] = mapped_column(ForeignKey("business_events.event_id"))
    task_id: Mapped[str] = mapped_column(ForeignKey("service_tasks.task_id"))
    session_id: Mapped[str | None] = mapped_column(ForeignKey("sessions.session_id"))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    audience: Mapped[str]
    message: Mapped[str]
    read_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), server_default=func.now())
