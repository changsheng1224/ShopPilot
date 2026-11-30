"""Read-only views returned by the commerce services."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, StrictInt

from shoppilot.contracts.common import Cents, Identifier, ReadModel

type Count = Annotated[StrictInt, Field(ge=0)]
type OrderStatus = Literal["CREATED", "PAID", "SHIPPED", "DELIVERED", "COMPLETED", "CANCELLED"]
type AfterSalesType = Literal["REFUND_ONLY", "RETURN_REFUND", "EXCHANGE"]
type AfterSalesStatus = Literal[
    "APPLIED", "APPROVED", "RETURNING", "RECEIVED", "REFUNDED", "REJECTED", "CLOSED"
]


class UserDTO(ReadModel):
    user_id: Identifier
    name: str
    vip_level: str
    default_address: str | None = None


class SkuDTO(ReadModel):
    sku_id: Identifier
    product_id: Identifier
    price_cents: Cents
    available_stock: Count
    frozen_stock: Count


class ProductDTO(ReadModel):
    product_id: Identifier
    shop_id: Identifier
    name: str
    category: str
    return_policy_tag: str
    skus: tuple[SkuDTO, ...]


class CouponDTO(ReadModel):
    coupon_id: Identifier
    coupon_type: Literal["platform", "shop", "full_reduction"]
    min_spend_cents: Cents
    valid_from: datetime
    valid_until: datetime
    discount_cents: Cents | None = None
    pay_rate_bps: Annotated[StrictInt, Field(ge=0, le=10_000)] | None = None
    mutex_group: str | None = None


class OrderItemDTO(ReadModel):
    item_id: Identifier
    sku_id: Identifier
    qty: Annotated[StrictInt, Field(gt=0)]
    unit_price_cents: Cents
    paid_cents: Cents
    refunded_cents: Cents


class TrackingEventDTO(ReadModel):
    occurred_at: datetime
    description: str


class ShipmentDTO(ReadModel):
    order_id: Identifier
    tracking_no: Identifier
    carrier: str
    status: str
    anomaly: Literal["none", "lost", "delayed", "damaged"]
    events: tuple[TrackingEventDTO, ...]


class AfterSalesDTO(ReadModel):
    after_sales_id: Identifier
    order_id: Identifier
    item_id: Identifier
    after_sales_type: AfterSalesType
    refund_cents: Cents
    status: AfterSalesStatus
    version: Count
    return_tracking_no: Identifier | None = None
    refund_id: Identifier | None = None


class OrderDetailDTO(ReadModel):
    order_id: Identifier
    user_id: Identifier
    shop_id: Identifier
    status: OrderStatus
    paid_cents: Cents
    shipping_cents: Cents
    shipping_address: str
    has_freight_insurance: bool
    version: Count
    items: tuple[OrderItemDTO, ...]
    shipments: tuple[ShipmentDTO, ...]
    after_sales: tuple[AfterSalesDTO, ...]


class DisputeTicketDTO(ReadModel):
    ticket_id: Identifier
    user_id: Identifier
    order_id: Identifier
    category: str
    summary: str
    evidence_refs: tuple[Identifier, ...]
    status: str
