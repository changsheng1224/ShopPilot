"""Policy decision and refund quote contracts."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, StrictInt

from shoppilot.contracts.common import Cents, Identifier, ReadModel

type PolicyDecision = Literal["allow", "require_human", "deny"]
type PolicyRuleId = Literal[
    "ADDRESS_EDITABLE",
    "ADDRESS_NOT_EDITABLE",
    "ALL_ITEMS_RETURNED",
    "DELIVERED_REFUND_REVIEW",
    "DIFFERENT_PRODUCT",
    "DISPUTED_REASON",
    "EXCHANGE_ELIGIBLE",
    "EXCHANGE_PRICE_DIFFERENCE",
    "FUTURE_DELIVERY_TIMESTAMP",
    "ITEM_AFTER_SALES_ACTIVE",
    "ITEM_ALREADY_RETURNED",
    "ITEM_NOT_ON_ORDER",
    "MISSING_DELIVERY_TIMESTAMP",
    "NON_RETURNABLE_PRODUCT",
    "NORMAL_TRANSIT",
    "NO_REFUND_AMOUNT",
    "ORDER_AFTER_SALES_ACTIVE",
    "ORDER_NOT_FOUND",
    "ORDER_STATE",
    "QUALITY_WARRANTY_REVIEW",
    "REFUND_ABOVE_LIMIT",
    "REFUND_ELIGIBLE",
    "REFUND_HISTORY_REVIEW",
    "RETURN_REQUIRED",
    "RETURN_WINDOW_EXPIRED",
    "SHIPMENT_REVIEW",
    "SKU_NOT_FOUND",
    "TARGET_NOT_FOUND",
    "TARGET_OUT_OF_STOCK",
    "WAIT_FOR_PENDING_REFUND",
]
type ReasonCode = Literal[
    "NO_REASON",
    "QUALITY_DEFECT",
    "DAMAGED",
    "WRONG_ITEM",
    "NOT_AS_DESCRIBED",
    "DELAYED",
    "OTHER",
]
type ReturnShippingPayer = Literal["merchant", "insurance", "buyer"]


class EligibilityResult(ReadModel):
    eligible: bool
    decision: PolicyDecision
    policy_rule_id: Identifier
    explanation: str
    facts: dict[str, object] = Field(default_factory=dict)


class RefundBreakdownLine(ReadModel):
    kind: Literal[
        "item_base",
        "promotion_clawback",
        "already_refunded",
        "in_flight_reserved",
        "shipping_refund",
        "balance_limit",
    ]
    label: str
    item_id: Identifier | None = None
    amount_cents: Cents


class RefundQuotePayload(ReadModel):
    order_id: Identifier
    order_version: Annotated[StrictInt, Field(ge=1)]
    item_ids: tuple[Identifier, ...]
    reason_code: ReasonCode
    max_refundable_cents: Cents
    shipping_refund_cents: Cents
    has_freight_insurance: bool
    return_shipping_payer: ReturnShippingPayer
    breakdown: tuple[RefundBreakdownLine, ...]
    quoted_at: datetime
    expires_at: datetime


class RefundQuote(RefundQuotePayload):
    quote_hash: Identifier
