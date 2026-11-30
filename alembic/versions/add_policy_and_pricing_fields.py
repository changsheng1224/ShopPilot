"""add policy and pricing fields"""

import sqlalchemy as sa

from alembic import op

revision: str = "0002_policy_pricing"
down_revision: str | tuple[str, ...] | None = "0001_init"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    with op.batch_alter_table("coupons") as batch_op:
        batch_op.add_column(sa.Column("applicable_category", sa.String(), nullable=True))
        batch_op.create_check_constraint(
            "ck_coupon_shop_required", "coupon_type != 'shop' OR shop_id IS NOT NULL"
        )
        batch_op.create_check_constraint(
            "ck_coupon_platform_no_shop", "coupon_type != 'platform' OR shop_id IS NULL"
        )

    with op.batch_alter_table("orders") as batch_op:
        batch_op.add_column(
            sa.Column(
                "applied_promotions",
                sa.JSON(),
                server_default=sa.text("'[]'"),
                nullable=False,
            )
        )
        batch_op.add_column(sa.Column("cancel_reason", sa.String(), nullable=True))

    with op.batch_alter_table("order_items") as batch_op:
        batch_op.create_check_constraint(
            "ck_order_item_refund_cap", "refunded_cents <= paid_cents"
        )

    with op.batch_alter_table("after_sales") as batch_op:
        batch_op.add_column(
            sa.Column(
                "shipping_refund_cents",
                sa.Integer(),
                server_default="0",
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column("reason_code", sa.String(), server_default="OTHER", nullable=False)
        )
        batch_op.add_column(
            sa.Column("reason", sa.String(), server_default="", nullable=False)
        )
        batch_op.add_column(sa.Column("target_sku_id", sa.String(), nullable=True))
        batch_op.create_foreign_key(
            "fk_after_sales_target_sku_id", "skus", ["target_sku_id"], ["sku_id"]
        )
        batch_op.create_check_constraint(
            "ck_shipping_refund_cents_integer_min",
            "shipping_refund_cents >= 0 AND "
            "shipping_refund_cents = CAST(shipping_refund_cents AS BIGINT)",
        )
        batch_op.create_check_constraint(
            "ck_after_sales_reason_code",
            "reason_code IN ('NO_REASON','QUALITY_DEFECT','DAMAGED',"
            "'WRONG_ITEM','NOT_AS_DESCRIBED','DELAYED','OTHER')",
        )


def downgrade() -> None:
    with op.batch_alter_table("after_sales") as batch_op:
        batch_op.drop_constraint("ck_after_sales_reason_code", type_="check")
        batch_op.drop_constraint("ck_shipping_refund_cents_integer_min", type_="check")
        batch_op.drop_constraint("fk_after_sales_target_sku_id", type_="foreignkey")
        batch_op.drop_column("target_sku_id")
        batch_op.drop_column("reason")
        batch_op.drop_column("reason_code")
        batch_op.drop_column("shipping_refund_cents")

    with op.batch_alter_table("order_items") as batch_op:
        batch_op.drop_constraint("ck_order_item_refund_cap", type_="check")

    with op.batch_alter_table("orders") as batch_op:
        batch_op.drop_column("cancel_reason")
        batch_op.drop_column("applied_promotions")

    with op.batch_alter_table("coupons") as batch_op:
        batch_op.drop_constraint("ck_coupon_platform_no_shop", type_="check")
        batch_op.drop_constraint("ck_coupon_shop_required", type_="check")
        batch_op.drop_column("applicable_category")
