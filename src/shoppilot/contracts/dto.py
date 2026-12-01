"""Read-only views returned by the commerce services."""

from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, PlainSerializer, StrictBool, StrictInt

from shoppilot.contracts.common import Cents, Identifier, ReadModel
from shoppilot.contracts.policy import ReasonCode

type Count = Annotated[StrictInt, Field(ge=0)]
type OrderStatus = Literal["CREATED", "PAID", "SHIPPED", "DELIVERED", "COMPLETED", "CANCELLED"]
type AfterSalesType = Literal["REFUND_ONLY", "RETURN_REFUND", "EXCHANGE"]
type AfterSalesStatus = Literal[
    "APPLIED", "APPROVED", "RETURNING", "RECEIVED", "REFUNDED", "REJECTED", "CLOSED"
]


ACTIVE_AFTER_SALES_STATUSES = ("APPLIED", "APPROVED", "RETURNING", "RECEIVED")


def _freeze_str_map(value: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType(dict(sorted(value.items())))


FrozenStrMap = Annotated[
    Mapping[str, str],
    AfterValidator(_freeze_str_map),
    PlainSerializer(dict, return_type=dict[str, str]),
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
    specs: FrozenStrMap = Field(default_factory=lambda: MappingProxyType({}))
    dispatch_within_hours: Count | None = None


class SkuDetailDTO(SkuDTO):
    shop_id: Identifier
    product_name: str
    category: str
    return_policy_tag: str
    alternatives: tuple[SkuDTO, ...]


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
    shop_id: Identifier | None = None
    applicable_category: str | None = None
    min_spend_cents: Cents
    valid_from: datetime
    valid_until: datetime
    discount_cents: Cents | None = None
    pay_rate_bps: Annotated[StrictInt, Field(ge=0, le=10_000)] | None = None
    mutex_group: str | None = None


class UserCouponDTO(CouponDTO):
    user_coupon_id: Identifier
    is_redeemed: bool


class AppliedPromotionDTO(ReadModel):
    promotion_id: Identifier
    promotion_type: Literal["full_reduction", "shop", "platform", "vip"]
    min_spend_cents: Cents = 0
    discount_cents: Cents
    shop_id: Identifier | None = None
    applicable_category: str | None = None


class OrderItemDTO(ReadModel):
    item_id: Identifier
    sku_id: Identifier
    qty: Annotated[StrictInt, Field(gt=0)]
    unit_price_cents: Cents
    paid_cents: Cents
    refunded_cents: Cents


class TrackingEventDTO(ReadModel):
    occurred_at: datetime | None = None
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
    full_line_refund: StrictBool | None = None
    shipping_refund_cents: Cents = 0
    reason_code: ReasonCode = "OTHER"
    reason: str = ""
    target_sku_id: Identifier | None = None
    status: AfterSalesStatus
    version: Count
    return_tracking_no: Identifier | None = None
    refund_id: Identifier | None = None

    @property
    def settled(self) -> bool:
        return self.status == "REFUNDED" or self.refund_id is not None

    @property
    def removes_line(self) -> bool:
        return self.after_sales_type == "RETURN_REFUND" or (
            self.after_sales_type == "REFUND_ONLY" and self.full_line_refund is True
        )


class OrderSummaryDTO(ReadModel):
    order_id: Identifier
    user_id: Identifier
    shop_id: Identifier
    status: OrderStatus
    paid_cents: Cents
    created_at: datetime


class OrderCandidateDTO(ReadModel):
    order_id: Identifier
    item_id: Identifier
    sku_id: Identifier
    product_id: Identifier
    product_name: str
    category: str
    specs: FrozenStrMap
    shop_id: Identifier
    status: OrderStatus
    paid_cents: Cents
    version: Count
    created_at: datetime
    delivered_at: datetime | None


class OrderDetailDTO(ReadModel):
    order_id: Identifier
    user_id: Identifier
    shop_id: Identifier
    status: OrderStatus
    paid_cents: Cents
    shipping_cents: Cents
    shipping_address: str
    has_freight_insurance: bool
    applied_promotions: tuple[AppliedPromotionDTO, ...] = ()
    cancel_reason: str | None = None
    version: Count
    created_at: datetime | None = None
    paid_at: datetime | None = None
    shipped_at: datetime | None = None
    delivered_at: datetime | None = None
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
