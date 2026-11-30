"""Model-visible proposals and the server's confirmed request identity."""

import hashlib
import json
from typing import Annotated, Literal

from pydantic import Field, JsonValue

from shoppilot.contracts.common import Cents, Identifier, ReadModel
from shoppilot.contracts.fsm import AfterSalesIntent, ConfirmationSnapshot
from shoppilot.contracts.policy import ReasonCode, RefundQuote


class AddressProposal(ReadModel):
    order_id: Identifier
    new_address: Identifier


class ClaimProposal(ReadModel):
    order_id: Identifier
    item_id: Identifier
    reason: Identifier
    reason_code: ReasonCode
    refund_cents: Cents
    shipping_refund_cents: Cents


class ReturnProposal(ClaimProposal):
    after_sales_type: Literal["RETURN_REFUND"]


class RefundOnlyProposal(ClaimProposal):
    after_sales_type: Literal["REFUND_ONLY"]


class ExchangeProposal(ClaimProposal):
    after_sales_type: Literal["EXCHANGE"]
    target_sku_id: Identifier
    refund_cents: Annotated[Cents, Field(le=0)]
    shipping_refund_cents: Annotated[Cents, Field(le=0)]


PROPOSAL_SCHEMAS: dict[AfterSalesIntent, type[ReadModel]] = {
    "RETURN_REFUND": ReturnProposal,
    "REFUND_ONLY": RefundOnlyProposal,
    "EXCHANGE": ExchangeProposal,
    "CHANGE_ADDRESS": AddressProposal,
}


def build_idempotency_key(
    session_id: str,
    order_id: str,
    item_id: str | None,
    action_type: AfterSalesIntent,
    confirm_turn_id: int,
) -> str:
    wire = json.dumps(
        [session_id, order_id, item_id, action_type, confirm_turn_id],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(wire.encode("utf-8")).hexdigest()


def confirmation_business_args(snapshot: ConfirmationSnapshot) -> dict[str, JsonValue]:
    values = snapshot.model_dump(mode="json")
    values["after_sales_type"] = snapshot.intent
    return {name: values[name] for name in PROPOSAL_SCHEMAS[snapshot.intent].model_fields}


def max_claim_shipping_refund(
    intent: AfterSalesIntent | None, goods: int, quote: RefundQuote
) -> int:
    if intent == "REFUND_ONLY" and goods != quote.max_refundable_cents:
        return 0
    return quote.shipping_refund_cents
