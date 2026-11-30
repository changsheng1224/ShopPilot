"""Use the original merchandise price as the line refund cap."""

import sqlalchemy as sa

from alembic import op

revision = "0003_refund_limits"
down_revision = "0002_policy_pricing"
branch_labels = None
depends_on = None


def _replace_cap(expression: str) -> None:
    connection = op.get_bind()
    sqlite = connection.dialect.name == "sqlite"
    if sqlite:
        # Batch recreation temporarily drops a parent referenced by after_sales.
        connection.exec_driver_sql("PRAGMA defer_foreign_keys=ON")
    with op.batch_alter_table("order_items") as batch:
        batch.drop_constraint("ck_order_item_refund_cap", type_="check")
        batch.create_check_constraint("ck_order_item_refund_cap", expression)
    if sqlite:
        if connection.exec_driver_sql("PRAGMA foreign_key_check").first() is not None:
            raise RuntimeError("Refund limit migration would leave an invalid foreign key.")
        connection.exec_driver_sql("PRAGMA defer_foreign_keys=OFF")


def upgrade() -> None:
    _replace_cap("refunded_cents <= unit_price_cents * qty")


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text("SELECT 1 FROM order_items WHERE refunded_cents > paid_cents LIMIT 1")
    ):
        raise ValueError("Existing refunds exceed allocated payment; cannot restore the old cap.")
    _replace_cap("refunded_cents <= paid_cents")
