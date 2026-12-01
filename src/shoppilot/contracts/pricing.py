"""Deterministic pre-sale pricing and checkout draft contracts."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, StrictInt

from shoppilot.contracts.common import Cents, Identifier, ReadModel
from shoppilot.contracts.dto import SkuDTO


class CheckoutItemInput(ReadModel):
    sku_id: Identifier
    qty: Annotated[StrictInt, Field(gt=0)]


class PriceLineItem(ReadModel):
    sku_id: Identifier
    product_id: Identifier
    shop_id: Identifier
    product_name: str
    category: str
    qty: Annotated[StrictInt, Field(gt=0)]
    unit_price_cents: Cents
    subtotal_cents: Cents


class AppliedDiscountLine(ReadModel):
    layer: Literal["full_reduction", "shop", "platform", "vip", "floor_adjustment"]
    label: str
    coupon_id: Identifier | None = None
    user_coupon_id: Identifier | None = None
    min_spend_cents: Cents | None = None
    discount_cents: Cents


class OutOfStockItem(ReadModel):
    sku_id: Identifier
    product_id: Identifier
    requested_qty: Annotated[StrictInt, Field(gt=0)]
    available_stock: Annotated[StrictInt, Field(ge=0)]
    alternatives: tuple[SkuDTO, ...] = ()


class PriceQuote(ReadModel):
    user_id: Identifier
    in_stock: bool
    items: tuple[PriceLineItem, ...]
    out_of_stock_items: tuple[OutOfStockItem, ...] = ()
    original_total_cents: Cents
    discount_total_cents: Cents
    final_payable_cents: Cents
    applied_discounts: tuple[AppliedDiscountLine, ...] = ()
    selected_coupon_ids: tuple[Identifier, ...] = ()
    price_snapshot_at: datetime


class CheckoutDraft(ReadModel):
    draft_id: Identifier
    quote: PriceQuote
    requires_user_checkout_confirmation: Literal[True] = True
    notice: str
