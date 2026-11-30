"""Validated, self-contained commerce scenarios and their deterministic database rows."""

from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Annotated, Self

from pydantic import AfterValidator, BeforeValidator, Field, StrictBool, StrictInt, model_validator

from shoppilot.contracts.common import Cents, Identifier, ReadModel
from shoppilot.contracts.dto import (
    ACTIVE_AFTER_SALES_STATUSES,
    AfterSalesDTO,
    AppliedPromotionDTO,
    Count,
    CouponDTO,
    DisputeTicketDTO,
    OrderItemDTO,
    OrderStatus,
    ShipmentDTO,
    UserDTO,
)
from shoppilot.db.models import Base


def _timestamp_input(value: object) -> object:
    if not isinstance(value, (datetime, str)):
        raise ValueError("Expected a datetime or ISO timestamp.")
    return value


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


type SeedTime = Annotated[datetime, BeforeValidator(_timestamp_input), AfterValidator(_utc)]
type Version = Annotated[StrictInt, Field(ge=1)]
type SeedRows = dict[str, list[dict[str, object]]]


class ProductSeed(ReadModel):
    product_id: Identifier
    shop_id: Identifier
    name: str
    category: str
    return_policy_tag: str


class SkuSeed(ReadModel):
    sku_id: Identifier
    product_id: Identifier
    specs: dict[str, str]
    price_cents: Cents
    available_stock: Count
    frozen_stock: Count = 0
    dispatch_within_hours: Count


class CouponSeed(CouponDTO):
    valid_from: SeedTime
    valid_until: SeedTime

    @model_validator(mode="after")
    def check_terms(self) -> Self:
        if (self.discount_cents is None) == (self.pay_rate_bps is None):
            raise ValueError("Choose exactly one of discount_cents and pay_rate_bps.")
        if self.valid_from >= self.valid_until:
            raise ValueError("Coupon validity must end after it starts.")
        if self.coupon_type == "shop" and self.shop_id is None:
            raise ValueError("Shop coupons require shop_id.")
        if self.coupon_type == "platform" and self.shop_id is not None:
            raise ValueError("Platform coupons cannot bind to a shop_id.")
        return self


class UserCouponSeed(ReadModel):
    user_coupon_id: Identifier
    user_id: Identifier
    coupon_id: Identifier
    is_redeemed: StrictBool = False


class OrderSeed(ReadModel):
    order_id: Identifier
    user_id: Identifier
    shop_id: Identifier
    status: OrderStatus
    paid_cents: Cents
    shipping_cents: Cents
    shipping_address: str
    has_freight_insurance: StrictBool = False
    applied_promotions: tuple[AppliedPromotionDTO, ...] = ()
    cancel_reason: str | None = None
    version: Version = 1
    created_at: SeedTime | None = None
    paid_at: SeedTime | None = None
    shipped_at: SeedTime | None = None
    delivered_at: SeedTime | None = None
    created_days_ago: Count | None = None
    paid_days_ago: Count | None = None
    shipped_days_ago: Count | None = None
    delivered_days_ago: Count | None = None

    def database_row(self, anchor: datetime) -> dict[str, object]:
        row = self.model_dump()
        row["applied_promotions"] = [
            promo.model_dump(mode="json") for promo in self.applied_promotions
        ]
        times = []
        for event in ("created", "paid", "shipped", "delivered"):
            field = event + "_at"
            days = row.pop(event + "_days_ago")
            if days is not None:
                if row[field] is not None:
                    raise ValueError(f"Ambiguous {event} time for order {self.order_id}.")
                try:
                    row[field] = anchor - timedelta(days=days)
                except OverflowError as exc:
                    raise ValueError(f"{event} offset is outside the datetime range.") from exc
            if row[field] is not None:
                times.append(row[field])
        if row["created_at"] is None:
            row["created_at"] = min(times, default=anchor)
        return row


class OrderItemSeed(OrderItemDTO):
    order_id: Identifier
    refunded_cents: Cents = 0

    @model_validator(mode="after")
    def check_refund_cap(self) -> Self:
        if self.refunded_cents > self.unit_price_cents * self.qty:
            raise ValueError("refunded_cents cannot exceed the line gross price.")
        return self


class AfterSalesSeed(AfterSalesDTO):
    version: Version = 1


class BusinessSeedFile(ReadModel):
    anchor_time: SeedTime
    users: tuple[UserDTO, ...] = ()
    products: tuple[ProductSeed, ...] = ()
    skus: tuple[SkuSeed, ...] = ()
    coupons: tuple[CouponSeed, ...] = ()
    user_coupons: tuple[UserCouponSeed, ...] = ()
    orders: tuple[OrderSeed, ...] = ()
    order_items: tuple[OrderItemSeed, ...] = ()
    shipments: tuple[ShipmentDTO, ...] = ()
    after_sales: tuple[AfterSalesSeed, ...] = ()
    dispute_tickets: tuple[DisputeTicketDTO, ...] = ()

    def database_rows(self) -> SeedRows:
        rows: SeedRows = self.model_dump(exclude={"anchor_time", "orders", "shipments"})
        rows["orders"] = [order.database_row(self.anchor_time) for order in self.orders]
        # Tracking events are JSON columns, unlike the SQL datetime columns on orders and coupons.
        rows["shipments"] = [shipment.model_dump(mode="json") for shipment in self.shipments]
        for records in rows.values():
            for record in records:
                record.setdefault("created_at", self.anchor_time)
                record["updated_at"] = self.anchor_time
        return rows

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        rows = self.database_rows()
        for table in Base.metadata.sorted_tables:
            if table.name not in rows:
                continue
            records = rows[table.name]
            keys = {tuple(row[col.name] for col in table.primary_key) for row in records}
            if len(keys) != len(records):
                raise ValueError(f"Duplicate primary key in {table.name}.")
            for constraint in table.foreign_key_constraints:
                refs = constraint.elements
                parent = refs[0].column.table.name
                targets = {tuple(row[ref.column.name] for ref in refs) for row in rows[parent]}
                for row in records:
                    key = tuple(row[ref.parent.name] for ref in refs)
                    if any(part is None for part in key):
                        continue
                    if key not in targets:
                        raise ValueError(f"{table.name} refers to missing {parent} key {key!r}.")
        self._check_order_balances()
        return self

    def _check_order_balances(self) -> None:
        reserved: Counter[str] = Counter()
        freight: Counter[str] = Counter()
        paid: Counter[str] = Counter()
        used: Counter[str] = Counter()
        for case in self.after_sales:
            active = case.status in ACTIVE_AFTER_SALES_STATUSES
            if active:
                reserved[case.item_id] += case.refund_cents
            if active or case.status == "REFUNDED" or case.refund_id is not None:
                freight[case.order_id] += case.shipping_refund_cents
        for item in self.order_items:
            line_used = item.refunded_cents + reserved[item.item_id]
            if line_used > item.unit_price_cents * item.qty:
                raise ValueError(f"Refunds exceed gross price on {item.item_id}.")
            used[item.order_id] += line_used
            paid[item.order_id] += item.paid_cents
        for order in self.orders:
            goods = order.paid_cents - order.shipping_cents
            if goods != paid[order.order_id]:
                raise ValueError(f"Goods and shipping do not match total paid on {order.order_id}.")
            if used[order.order_id] > goods or freight[order.order_id] > order.shipping_cents:
                raise ValueError(f"Refunds exceed order balance on {order.order_id}.")
