"""Quote merchandise and original freight against the persisted order and its refund history."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from shoppilot.contracts.config import PolicyConfig, load_policy_config
from shoppilot.contracts.dto import ACTIVE_AFTER_SALES_STATUSES, OrderDetailDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import (
    ReasonCode,
    RefundBreakdownLine,
    RefundQuote,
    RefundQuotePayload,
    ReturnShippingPayer,
)
from shoppilot.services.idempotency import canonical_request_hash
from shoppilot.services.queries_orders import get_order_detail
from shoppilot.services.refund_amounts import merchandise_refund


def _utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    return now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)


def compute_quote_hash(quote_payload: dict[str, object]) -> str:
    payload = RefundQuotePayload.model_validate(quote_payload)
    fields = payload.model_dump(mode="json")
    fields["item_ids"] = sorted(payload.item_ids)
    return canonical_request_hash(fields)


def _remaining_freight(order: OrderDetailDTO, selected: set[str], quality: bool) -> int:
    if not quality and (order.status != "PAID" or order.shipped_at is not None):
        return 0
    returned: set[str] = set()
    pending: set[str] = set()
    used = 0
    for case in order.after_sales:
        settled = case.status == "REFUNDED" or case.refund_id is not None
        active = case.status in ACTIVE_AFTER_SALES_STATUSES
        if settled or active:
            used += case.shipping_refund_cents
            if case.after_sales_type == "RETURN_REFUND":
                (returned if settled else pending).add(case.item_id)
    current = selected - returned - pending
    if not current or not {item.item_id for item in order.items} <= returned | current:
        return 0
    return max(0, order.shipping_cents - used)


def calculate_refund_quote(
    session: Session,
    *,
    order_id: str,
    item_ids: Sequence[str],
    reason_code: ReasonCode,
    now: datetime | None = None,
    policy: PolicyConfig | None = None,
) -> RefundQuote:
    order = get_order_detail(session, order_id)
    if order is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Order not found.")
    if order.status in {"CREATED", "CANCELLED"}:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Order cannot be refunded.")
    config = policy or load_policy_config()
    amount, breakdown = merchandise_refund(session, order, item_ids, config)
    quality = reason_code in config.quality_reason_codes
    payer: ReturnShippingPayer = (
        "merchant" if quality else ("insurance" if order.has_freight_insurance else "buyer")
    )
    freight = _remaining_freight(order, set(item_ids), quality)
    if freight:
        breakdown += (
            RefundBreakdownLine(
                kind="shipping_refund", label="Original shipping", amount_cents=freight
            ),
        )
    instant = _utc(now)
    payload = RefundQuotePayload(
        order_id=order_id,
        order_version=order.version,
        item_ids=tuple(sorted(item_ids)),
        reason_code=reason_code,
        max_refundable_cents=amount,
        shipping_refund_cents=freight,
        return_shipping_payer=payer,
        has_freight_insurance=order.has_freight_insurance,
        breakdown=breakdown,
        quoted_at=instant,
        expires_at=instant + timedelta(minutes=config.quote_ttl_minutes),
    ).model_dump(mode="json")
    return RefundQuote.model_validate({**payload, "quote_hash": compute_quote_hash(payload)})


def verify_refund_quote(
    session: Session,
    quote: RefundQuote,
    *,
    now: datetime | None = None,
    policy: PolicyConfig | None = None,
) -> None:
    if (
        quote.quoted_at.tzinfo is None
        or quote.expires_at.tzinfo is None
        or not quote.quoted_at <= _utc(now) < quote.expires_at
    ):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Refund quote is outside its validity.")
    fresh = calculate_refund_quote(
        session,
        order_id=quote.order_id,
        item_ids=quote.item_ids,
        reason_code=quote.reason_code,
        now=quote.quoted_at,
        policy=policy,
    )
    if fresh.order_version != quote.order_version:
        raise ShopPilotDomainError(
            ErrorCode.VERSION_CONFLICT, "Refund quote order version changed."
        )
    if fresh != quote:
        raise ShopPilotDomainError(
            ErrorCode.INVALID_STATE, "Refund quote differs from current facts."
        )
