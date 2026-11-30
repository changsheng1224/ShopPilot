"""Policy decision and refund quote contracts."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, StrictInt

from shoppilot.contracts.common import Cents, Identifier, ReadModel

type PolicyDecision = Literal["allow", "require_human", "deny"]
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
