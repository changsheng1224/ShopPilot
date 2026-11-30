"""Pure transition guards over JSON fields owned by the server-side checkpoint."""

import hashlib
import json
from collections.abc import Mapping
from typing import Annotated, Literal, TypedDict

from pydantic import Field, ValidationError

from shoppilot.contracts.common import Cents, Identifier, ReadModel
from shoppilot.contracts.fsm import (
    AfterSalesIntent,
    ConfirmationChanges,
    ConfirmationSnapshot,
    FsmState,
)
from shoppilot.contracts.policy import EligibilityResult, ReasonCode, RefundQuote
from shoppilot.tools import compute_quote_hash


class GuardState(TypedDict, total=False):
    fsm_state: FsmState
    user_id: str
    session_id: str
    turn_index: int
    intent: AfterSalesIntent | None
    bound_order_id: str | None
    bound_order_version: int | None
    bound_item_id: str | None
    order_hint: str | None
    item_hint: str | None
    reason_code: ReasonCode | None
    reason: str | None
    target_sku_id: str | None
    new_address: str | None
    refund_cents: int | None
    shipping_refund_cents: int | None
    eligibility_result: dict[str, object] | None
    refund_quote: dict[str, object] | None
    confirmation_snapshot: dict[str, object] | None
    user_confirmed: bool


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


def can_enter_check_eligibility(state: GuardState) -> bool:
    version = state.get("bound_order_version")
    return (
        state.get("intent") in PROPOSAL_SCHEMAS
        and bool((state.get("bound_order_id") or "").strip())
        and type(version) is int
        and version > 0
        and (
            state.get("intent") == "CHANGE_ADDRESS"
            or bool((state.get("bound_item_id") or "").strip())
        )
    )


def _exchange_verified(facts: Mapping[str, object], target: str | None) -> bool:
    price, original = facts.get("target_price_cents"), facts.get("order_unit_price_cents")
    stock, qty = facts.get("available_stock"), facts.get("required_qty")
    return (
        bool(target)
        and facts.get("target_sku_id") == target
        and bool(facts.get("product_id"))
        and facts["product_id"] == facts.get("target_product_id")
        and type(price) is int
        and type(original) is int
        and price == original >= 0
        and type(stock) is int
        and type(qty) is int
        and stock >= qty > 0
    )


def max_claim_shipping_refund(
    intent: AfterSalesIntent | None, goods: int, quote: RefundQuote
) -> int:
    if intent == "REFUND_ONLY" and goods != quote.max_refundable_cents:
        return 0
    return quote.shipping_refund_cents


def _quote_for_claim(state: GuardState, facts: Mapping[str, object]) -> RefundQuote | None:
    quote = RefundQuote.model_validate_json(json.dumps(state.get("refund_quote")), strict=True)
    goods, shipping = state.get("refund_cents"), state.get("shipping_refund_cents")
    if (
        quote.order_id == state.get("bound_order_id")
        and quote.order_version == state.get("bound_order_version")
        and quote.item_ids == (state.get("bound_item_id"),)
        and quote.reason_code == state.get("reason_code")
        and compute_quote_hash(quote.model_dump(exclude={"quote_hash"})) == quote.quote_hash
        and type(goods) is int
        and goods == facts.get("refund_cents")
        and 0 <= goods <= quote.max_refundable_cents
        and type(shipping) is int
        and 0 <= shipping <= max_claim_shipping_refund(state.get("intent"), goods, quote)
    ):
        return quote
    return None


def prepare_confirmation_snapshot(state: GuardState) -> ConfirmationSnapshot | None:
    if not can_enter_check_eligibility(state):
        return None
    intent = state.get("intent")
    try:
        eligibility = EligibilityResult.model_validate(state.get("eligibility_result"), strict=True)
        facts = eligibility.facts
        if not eligibility.eligible or eligibility.decision != "allow":
            return None
        if (facts.get("order_id"), facts.get("order_version")) != (
            state.get("bound_order_id"),
            state.get("bound_order_version"),
        ):
            return None
        if intent == "CHANGE_ADDRESS":
            if "after_sales_type" in facts or state.get("refund_quote") is not None:
                return None
        elif (facts.get("after_sales_type"), facts.get("item_id"), facts.get("reason_code")) != (
            intent,
            state.get("bound_item_id"),
            state.get("reason_code"),
        ):
            return None
        quote_hash = None
        if intent == "EXCHANGE":
            if state.get("refund_quote") is not None or not _exchange_verified(
                facts, state.get("target_sku_id")
            ):
                return None
        elif intent in ("REFUND_ONLY", "RETURN_REFUND"):
            quote = _quote_for_claim(state, facts)
            if quote is None:
                return None
            quote_hash = quote.quote_hash
        return ConfirmationSnapshot.model_validate(
            {
                "intent": intent,
                "order_id": state.get("bound_order_id"),
                "order_version": state.get("bound_order_version"),
                "item_id": state.get("bound_item_id"),
                "reason": state.get("reason"),
                "reason_code": state.get("reason_code"),
                "target_sku_id": state.get("target_sku_id"),
                "new_address": state.get("new_address"),
                "refund_cents": state.get("refund_cents") or 0,
                "shipping_refund_cents": state.get("shipping_refund_cents") or 0,
                "quote_hash": quote_hash,
            },
            strict=True,
        )
    except ValidationError:
        return None


def can_enter_awaiting_confirm(state: GuardState) -> bool:
    return prepare_confirmation_snapshot(state) is not None


def confirmed_mutation_args(
    state: GuardState, proposed_args: Mapping[str, object]
) -> dict[str, object] | None:
    if state.get("fsm_state") not in ("AWAITING_USER_CONFIRM", "EXECUTE_MUTATION"):
        return None
    session_id = state.get("session_id")
    if state.get("user_confirmed") is not True or not session_id or not session_id.strip():
        return None
    current = prepare_confirmation_snapshot(state)
    if current is None:
        return None
    try:
        snapshot = ConfirmationSnapshot.model_validate(
            state.get("confirmation_snapshot"), strict=True
        )
        proposal = PROPOSAL_SCHEMAS[snapshot.intent].model_validate(proposed_args, strict=True)
    except ValidationError:
        return None
    turn = snapshot.confirm_turn_id
    if turn is None or turn > state.get("turn_index", 0):
        return None
    if current.model_copy(update={"confirm_turn_id": turn}) != snapshot:
        return None
    args = proposal.model_dump()
    expected = snapshot.model_dump()
    expected["after_sales_type"] = snapshot.intent
    if any(value != expected[key] for key, value in args.items()):
        return None
    args["idempotency_key"] = build_idempotency_key(
        session_id, snapshot.order_id, snapshot.item_id, snapshot.intent, turn
    )
    if snapshot.intent == "CHANGE_ADDRESS":
        args["expected_version"] = snapshot.order_version
    else:
        args["expected_order_version"] = snapshot.order_version
        if snapshot.quote_hash is not None:
            args["quote"] = state["refund_quote"]
    return args


def can_enter_execute_mutation(state: GuardState, proposed_args: Mapping[str, object]) -> bool:
    return confirmed_mutation_args(state, proposed_args) is not None


def reset_stale_confirmation_state(
    state: GuardState, *, changes: ConfirmationChanges
) -> GuardState:
    intent = changes.intent or state.get("intent")
    patch = GuardState(
        intent=intent,
        eligibility_result=None,
        refund_quote=None,
        confirmation_snapshot=None,
        user_confirmed=False,
    )
    order_changed = changes.order_id is not None and changes.order_id != state.get("bound_order_id")
    item_changed = changes.item_id is not None and changes.item_id != state.get("bound_item_id")
    if order_changed:
        patch.update(
            GuardState(order_hint=changes.order_id, bound_order_id=None, bound_order_version=None)
        )
    if order_changed or item_changed:
        patch.update(GuardState(item_hint=changes.item_id, bound_item_id=None))
    if intent != state.get("intent") or order_changed or item_changed:
        patch.update(
            GuardState(
                refund_cents=None, shipping_refund_cents=None, target_sku_id=None, new_address=None
            )
        )
    if intent == "CHANGE_ADDRESS":
        patch.update(GuardState(bound_item_id=None, item_hint=None, reason_code=None, reason=None))
        if changes.new_address is not None:
            patch["new_address"] = changes.new_address
    else:
        if changes.reason is not None:
            patch["reason"] = changes.reason
        if changes.reason_code is not None:
            patch["reason_code"] = changes.reason_code
        if intent == "EXCHANGE" and changes.target_sku_id is not None:
            patch["target_sku_id"] = changes.target_sku_id
        if intent in ("RETURN_REFUND", "REFUND_ONLY"):
            if changes.refund_cents is not None:
                patch["refund_cents"] = changes.refund_cents
            if changes.shipping_refund_cents is not None:
                patch["shipping_refund_cents"] = changes.shipping_refund_cents
    merged: GuardState = {**state, **patch}
    patch["fsm_state"] = (
        "CHECK_ELIGIBILITY" if can_enter_check_eligibility(merged) else "IDENTIFY_ORDER"
    )
    return patch
