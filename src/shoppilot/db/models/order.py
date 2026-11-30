from datetime import datetime

from sqlalchemy import JSON, CheckConstraint, ForeignKey, UniqueConstraint, false
from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, Timestamps, UTCDateTime, integer_minimum


class Order(Timestamps, Base):
    __tablename__ = "orders"
    __table_args__ = (
        integer_minimum("paid_cents"),
        integer_minimum("shipping_cents"),
        integer_minimum("version", 1),
        CheckConstraint(
            "status IN ('CREATED','PAID','SHIPPED','DELIVERED','COMPLETED','CANCELLED')",
            name="ck_order_status",
        ),
        UniqueConstraint("order_id", "user_id", name="uq_order_owner"),
    )

    order_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    shop_id: Mapped[str]
    paid_cents: Mapped[int]
    shipping_cents: Mapped[int]
    shipping_address: Mapped[str]
    has_freight_insurance: Mapped[bool] = mapped_column(server_default=false())
    applied_promotions: Mapped[list[dict[str, object]]] = mapped_column(
        JSON, default=list, server_default="[]"
    )
    cancel_reason: Mapped[str | None] = mapped_column(default=None)
    status: Mapped[str]
    version: Mapped[int] = mapped_column(server_default="1")
    paid_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    shipped_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    delivered_at: Mapped[datetime | None] = mapped_column(UTCDateTime())


class OrderItem(Timestamps, Base):
    __tablename__ = "order_items"
    __table_args__ = (
        integer_minimum("qty", 1),
        integer_minimum("unit_price_cents"),
        integer_minimum("paid_cents"),
        integer_minimum("refunded_cents"),
        CheckConstraint(
            "refunded_cents <= unit_price_cents * qty", name="ck_order_item_refund_cap"
        ),
        UniqueConstraint("order_id", "item_id", name="uq_item_in_order"),
    )

    item_id: Mapped[str] = mapped_column(primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.order_id"))
    sku_id: Mapped[str] = mapped_column(ForeignKey("skus.sku_id"))
    qty: Mapped[int]
    unit_price_cents: Mapped[int]
    paid_cents: Mapped[int]
    refunded_cents: Mapped[int] = mapped_column(server_default="0")
