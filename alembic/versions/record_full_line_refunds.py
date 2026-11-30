"""Preserve the disposition of cash-only refunds at application time."""

import sqlalchemy as sa

from alembic import op

revision = "0004_full_line_refunds"
down_revision = "0003_refund_limits"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("after_sales", sa.Column("full_line_refund", sa.Boolean(), nullable=True))
    # The gross line price bounds every historical quote. For a lone case on an
    # undiscounted order the allocated payment is also the exact original quote.
    op.execute("""
        UPDATE after_sales SET full_line_refund = TRUE
        WHERE after_sales_type = 'REFUND_ONLY' AND refund_cents > 0
        AND (status = 'REFUNDED' OR refund_id IS NOT NULL) AND EXISTS (
            SELECT 1 FROM order_items i WHERE i.item_id = after_sales.item_id
            AND (after_sales.refund_cents = i.unit_price_cents * i.qty OR
                 (after_sales.refund_cents = i.paid_cents AND EXISTS (
                     SELECT 1 FROM orders o WHERE o.order_id = after_sales.order_id
                     AND CAST(o.applied_promotions AS TEXT) NOT LIKE '%"full_reduction"%'
                 )))
        )
    """)
    op.execute("""
        UPDATE after_sales SET full_line_refund = (
            refund_cents = (SELECT i.paid_cents FROM order_items i
                            WHERE i.item_id = after_sales.item_id)
        )
        WHERE after_sales_type = 'REFUND_ONLY' AND full_line_refund IS NULL
        AND refund_cents <= (SELECT i.paid_cents FROM order_items i
                             WHERE i.item_id = after_sales.item_id)
        AND NOT EXISTS (SELECT 1 FROM after_sales other WHERE other.order_id = after_sales.order_id
                        AND other.after_sales_id <> after_sales.after_sales_id)
        AND EXISTS (SELECT 1 FROM orders o WHERE o.order_id = after_sales.order_id
                    AND CAST(o.applied_promotions AS TEXT) = '[]')
        AND NOT EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = after_sales.order_id
                        AND i.refunded_cents <> CASE WHEN i.item_id = after_sales.item_id AND
                        (after_sales.status = 'REFUNDED' OR after_sales.refund_id IS NOT NULL)
                        THEN after_sales.refund_cents ELSE 0 END)
    """)


def downgrade() -> None:
    op.drop_column("after_sales", "full_line_refund")
