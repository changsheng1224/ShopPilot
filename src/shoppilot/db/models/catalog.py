from datetime import datetime

from sqlalchemy import JSON, CheckConstraint, ForeignKey, false
from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, Timestamps, UTCDateTime, integer_minimum


class Product(Timestamps, Base):
    __tablename__ = "products"

    product_id: Mapped[str] = mapped_column(primary_key=True)
    shop_id: Mapped[str]
    name: Mapped[str]
    category: Mapped[str]
    return_policy_tag: Mapped[str]


class Sku(Timestamps, Base):
    __tablename__ = "skus"
    __table_args__ = (
        integer_minimum("price_cents"),
        integer_minimum("available_stock"),
        integer_minimum("frozen_stock"),
        integer_minimum("dispatch_within_hours"),
    )

    sku_id: Mapped[str] = mapped_column(primary_key=True)
    product_id: Mapped[str] = mapped_column(ForeignKey("products.product_id"))
    specs: Mapped[dict[str, str]] = mapped_column(JSON)
    price_cents: Mapped[int]
    available_stock: Mapped[int]
    frozen_stock: Mapped[int] = mapped_column(server_default="0")
    dispatch_within_hours: Mapped[int]


class Coupon(Timestamps, Base):
    __tablename__ = "coupons"
    __table_args__ = (
        CheckConstraint(
            "coupon_type IN ('platform','shop','full_reduction')", name="ck_coupon_type"
        ),
        CheckConstraint(
            "coupon_type != 'shop' OR shop_id IS NOT NULL", name="ck_coupon_shop_required"
        ),
        CheckConstraint(
            "coupon_type != 'platform' OR shop_id IS NULL", name="ck_coupon_platform_no_shop"
        ),
        integer_minimum("min_spend_cents"),
        integer_minimum("discount_cents"),
        integer_minimum("pay_rate_bps"),
        CheckConstraint("pay_rate_bps <= 10000", name="ck_coupon_rate_ceiling"),
        CheckConstraint(
            "(discount_cents IS NULL) <> (pay_rate_bps IS NULL)", name="ck_coupon_one_discount"
        ),
        CheckConstraint("valid_until > valid_from", name="ck_coupon_validity"),
    )

    coupon_id: Mapped[str] = mapped_column(primary_key=True)
    coupon_type: Mapped[str]
    shop_id: Mapped[str | None]
    applicable_category: Mapped[str | None] = mapped_column(default=None)
    min_spend_cents: Mapped[int]
    discount_cents: Mapped[int | None]
    pay_rate_bps: Mapped[int | None]
    mutex_group: Mapped[str | None]
    valid_from: Mapped[datetime] = mapped_column(UTCDateTime())
    valid_until: Mapped[datetime] = mapped_column(UTCDateTime())


class UserCoupon(Timestamps, Base):
    __tablename__ = "user_coupons"

    user_coupon_id: Mapped[str] = mapped_column(primary_key=True)
    coupon_id: Mapped[str] = mapped_column(ForeignKey("coupons.coupon_id"))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    is_redeemed: Mapped[bool] = mapped_column(server_default=false())
