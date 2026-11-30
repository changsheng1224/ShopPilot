"""create commerce schema"""

import sqlalchemy as sa

from alembic import op

revision: str = "0001_init"
down_revision: str | tuple[str, ...] | None = None
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    _create_users_and_coupons()
    _create_catalog()
    _create_orders()
    _create_service_records()


def _create_users_and_coupons() -> None:
    op.create_table(
        "users",
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("vip_level", sa.String(), nullable=False),
        sa.Column("default_address", sa.String(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("user_id"),
    )
    op.create_table(
        "coupons",
        sa.Column("coupon_id", sa.String(), nullable=False),
        sa.Column("coupon_type", sa.String(), nullable=False),
        sa.Column("shop_id", sa.String(), nullable=True),
        sa.Column("min_spend_cents", sa.Integer(), nullable=False),
        sa.Column("discount_cents", sa.Integer(), nullable=True),
        sa.Column("pay_rate_bps", sa.Integer(), nullable=True),
        sa.Column("mutex_group", sa.String(), nullable=True),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_until", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "coupon_type IN ('platform','shop','full_reduction')", name="ck_coupon_type"
        ),
        sa.CheckConstraint(
            "(discount_cents IS NULL) <> (pay_rate_bps IS NULL)", name="ck_coupon_one_discount"
        ),
        sa.CheckConstraint(
            "discount_cents >= 0 AND discount_cents = CAST(discount_cents AS BIGINT)",
            name="ck_discount_cents_integer_min",
        ),
        sa.CheckConstraint(
            "min_spend_cents >= 0 AND min_spend_cents = CAST(min_spend_cents AS BIGINT)",
            name="ck_min_spend_cents_integer_min",
        ),
        sa.CheckConstraint("pay_rate_bps <= 10000", name="ck_coupon_rate_ceiling"),
        sa.CheckConstraint(
            "pay_rate_bps >= 0 AND pay_rate_bps = CAST(pay_rate_bps AS BIGINT)",
            name="ck_pay_rate_bps_integer_min",
        ),
        sa.CheckConstraint("valid_until > valid_from", name="ck_coupon_validity"),
        sa.PrimaryKeyConstraint("coupon_id"),
    )
    op.create_table(
        "user_coupons",
        sa.Column("user_coupon_id", sa.String(), nullable=False),
        sa.Column("coupon_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("is_redeemed", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["coupon_id"],
            ["coupons.coupon_id"],
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.user_id"],
        ),
        sa.PrimaryKeyConstraint("user_coupon_id"),
    )


def _create_catalog() -> None:
    op.create_table(
        "products",
        sa.Column("product_id", sa.String(), nullable=False),
        sa.Column("shop_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("category", sa.String(), nullable=False),
        sa.Column("return_policy_tag", sa.String(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("product_id"),
    )
    op.create_table(
        "skus",
        sa.Column("sku_id", sa.String(), nullable=False),
        sa.Column("product_id", sa.String(), nullable=False),
        sa.Column("specs", sa.JSON(), nullable=False),
        sa.Column("price_cents", sa.Integer(), nullable=False),
        sa.Column("available_stock", sa.Integer(), nullable=False),
        sa.Column("frozen_stock", sa.Integer(), server_default="0", nullable=False),
        sa.Column("dispatch_within_hours", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "available_stock >= 0 AND available_stock = CAST(available_stock AS BIGINT)",
            name="ck_available_stock_integer_min",
        ),
        sa.CheckConstraint(
            "dispatch_within_hours >= 0 AND "
            "dispatch_within_hours = CAST(dispatch_within_hours AS BIGINT)",
            name="ck_dispatch_within_hours_integer_min",
        ),
        sa.CheckConstraint(
            "frozen_stock >= 0 AND frozen_stock = CAST(frozen_stock AS BIGINT)",
            name="ck_frozen_stock_integer_min",
        ),
        sa.CheckConstraint(
            "price_cents >= 0 AND price_cents = CAST(price_cents AS BIGINT)",
            name="ck_price_cents_integer_min",
        ),
        sa.ForeignKeyConstraint(
            ["product_id"],
            ["products.product_id"],
        ),
        sa.PrimaryKeyConstraint("sku_id"),
    )


def _create_orders() -> None:
    op.create_table(
        "orders",
        sa.Column("order_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("shop_id", sa.String(), nullable=False),
        sa.Column("paid_cents", sa.Integer(), nullable=False),
        sa.Column("shipping_cents", sa.Integer(), nullable=False),
        sa.Column("shipping_address", sa.String(), nullable=False),
        sa.Column("has_freight_insurance", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
        sa.Column("paid_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("shipped_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('CREATED','PAID','SHIPPED','DELIVERED','COMPLETED','CANCELLED')",
            name="ck_order_status",
        ),
        sa.CheckConstraint(
            "paid_cents >= 0 AND paid_cents = CAST(paid_cents AS BIGINT)",
            name="ck_paid_cents_integer_min",
        ),
        sa.CheckConstraint(
            "shipping_cents >= 0 AND shipping_cents = CAST(shipping_cents AS BIGINT)",
            name="ck_shipping_cents_integer_min",
        ),
        sa.CheckConstraint(
            "version >= 1 AND version = CAST(version AS BIGINT)", name="ck_version_integer_min"
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.user_id"],
        ),
        sa.PrimaryKeyConstraint("order_id"),
        sa.UniqueConstraint("order_id", "user_id", name="uq_order_owner"),
    )
    op.create_table(
        "order_items",
        sa.Column("item_id", sa.String(), nullable=False),
        sa.Column("order_id", sa.String(), nullable=False),
        sa.Column("sku_id", sa.String(), nullable=False),
        sa.Column("qty", sa.Integer(), nullable=False),
        sa.Column("unit_price_cents", sa.Integer(), nullable=False),
        sa.Column("paid_cents", sa.Integer(), nullable=False),
        sa.Column("refunded_cents", sa.Integer(), server_default="0", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "paid_cents >= 0 AND paid_cents = CAST(paid_cents AS BIGINT)",
            name="ck_paid_cents_integer_min",
        ),
        sa.CheckConstraint("qty >= 1 AND qty = CAST(qty AS BIGINT)", name="ck_qty_integer_min"),
        sa.CheckConstraint(
            "refunded_cents >= 0 AND refunded_cents = CAST(refunded_cents AS BIGINT)",
            name="ck_refunded_cents_integer_min",
        ),
        sa.CheckConstraint(
            "unit_price_cents >= 0 AND unit_price_cents = CAST(unit_price_cents AS BIGINT)",
            name="ck_unit_price_cents_integer_min",
        ),
        sa.ForeignKeyConstraint(
            ["order_id"],
            ["orders.order_id"],
        ),
        sa.ForeignKeyConstraint(
            ["sku_id"],
            ["skus.sku_id"],
        ),
        sa.PrimaryKeyConstraint("item_id"),
        sa.UniqueConstraint("order_id", "item_id", name="uq_item_in_order"),
    )


def _create_service_records() -> None:
    op.create_table(
        "shipments",
        sa.Column("tracking_no", sa.String(), nullable=False),
        sa.Column("order_id", sa.String(), nullable=False),
        sa.Column("carrier", sa.String(), nullable=False),
        sa.Column("events", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("anomaly", sa.String(), server_default="none", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "anomaly IN ('none','lost','delayed','damaged')", name="ck_shipment_anomaly"
        ),
        sa.ForeignKeyConstraint(
            ["order_id"],
            ["orders.order_id"],
        ),
        sa.PrimaryKeyConstraint("tracking_no"),
    )
    op.create_table(
        "after_sales",
        sa.Column("after_sales_id", sa.String(), nullable=False),
        sa.Column("order_id", sa.String(), nullable=False),
        sa.Column("item_id", sa.String(), nullable=False),
        sa.Column("after_sales_type", sa.String(), nullable=False),
        sa.Column("refund_cents", sa.Integer(), nullable=False),
        sa.Column("return_tracking_no", sa.String(), nullable=True),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
        sa.Column("refund_id", sa.String(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "after_sales_type IN ('REFUND_ONLY','RETURN_REFUND','EXCHANGE')",
            name="ck_after_sales_type",
        ),
        sa.CheckConstraint(
            "status IN ('APPLIED','APPROVED','RETURNING','RECEIVED',"
            "'REFUNDED','REJECTED','CLOSED')",
            name="ck_after_sales_status",
        ),
        sa.CheckConstraint(
            "refund_cents >= 0 AND refund_cents = CAST(refund_cents AS BIGINT)",
            name="ck_refund_cents_integer_min",
        ),
        sa.CheckConstraint(
            "version >= 1 AND version = CAST(version AS BIGINT)", name="ck_version_integer_min"
        ),
        sa.ForeignKeyConstraint(
            ["order_id", "item_id"],
            ["order_items.order_id", "order_items.item_id"],
        ),
        sa.PrimaryKeyConstraint("after_sales_id"),
    )
    op.create_table(
        "dispute_tickets",
        sa.Column("ticket_id", sa.String(), nullable=False),
        sa.Column("order_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("category", sa.String(), nullable=False),
        sa.Column("summary", sa.String(), nullable=False),
        sa.Column("evidence_refs", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["order_id", "user_id"],
            ["orders.order_id", "orders.user_id"],
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.user_id"],
        ),
        sa.PrimaryKeyConstraint("ticket_id"),
    )
    op.create_table(
        "idempotency_records",
        sa.Column("idempotency_key", sa.String(), nullable=False),
        sa.Column("operation", sa.String(), nullable=False),
        sa.Column("request_hash", sa.String(), nullable=False),
        sa.Column("response_snapshot_json", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("idempotency_key", "operation"),
    )


def downgrade() -> None:
    op.drop_table("after_sales")
    op.drop_table("shipments")
    op.drop_table("order_items")
    op.drop_table("dispute_tickets")
    op.drop_table("user_coupons")
    op.drop_table("skus")
    op.drop_table("orders")
    op.drop_table("users")
    op.drop_table("products")
    op.drop_table("idempotency_records")
    op.drop_table("coupons")
