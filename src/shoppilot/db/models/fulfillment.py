from sqlalchemy import JSON, CheckConstraint, ForeignKey, ForeignKeyConstraint
from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, Timestamps, integer_minimum


class Shipment(Timestamps, Base):
    __tablename__ = "shipments"
    __table_args__ = (
        CheckConstraint(
            "anomaly IN ('none','lost','delayed','damaged')", name="ck_shipment_anomaly"
        ),
    )
    tracking_no: Mapped[str] = mapped_column(primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.order_id"))
    carrier: Mapped[str]
    events: Mapped[list[dict[str, str]]] = mapped_column(JSON)
    status: Mapped[str]
    anomaly: Mapped[str] = mapped_column(server_default="none")


class AfterSales(Timestamps, Base):
    __tablename__ = "after_sales"
    __table_args__ = (
        ForeignKeyConstraint(
            ["order_id", "item_id"], ["order_items.order_id", "order_items.item_id"]
        ),
        integer_minimum("refund_cents"),
        integer_minimum("version", 1),
        CheckConstraint(
            "after_sales_type IN ('REFUND_ONLY','RETURN_REFUND','EXCHANGE')",
            name="ck_after_sales_type",
        ),
        CheckConstraint(
            "status IN ('APPLIED','APPROVED','RETURNING','RECEIVED',"
            "'REFUNDED','REJECTED','CLOSED')",
            name="ck_after_sales_status",
        ),
    )

    after_sales_id: Mapped[str] = mapped_column(primary_key=True)
    order_id: Mapped[str]
    item_id: Mapped[str]
    after_sales_type: Mapped[str]
    refund_cents: Mapped[int]
    return_tracking_no: Mapped[str | None]
    status: Mapped[str]
    version: Mapped[int] = mapped_column(server_default="1")
    refund_id: Mapped[str | None]


class DisputeTicket(Timestamps, Base):
    __tablename__ = "dispute_tickets"
    __table_args__ = (
        ForeignKeyConstraint(["order_id", "user_id"], ["orders.order_id", "orders.user_id"]),
    )

    ticket_id: Mapped[str] = mapped_column(primary_key=True)
    order_id: Mapped[str]
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    category: Mapped[str]
    summary: Mapped[str]
    evidence_refs: Mapped[list[str]] = mapped_column(JSON)
    status: Mapped[str]
