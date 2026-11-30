"""Controlled commerce writes. Each successful call commits its own business receipt."""

from collections.abc import Callable, Sequence
from uuid import uuid4

from sqlalchemy import ColumnElement, func, or_, select, update
from sqlalchemy.orm import Session

from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.dto import ACTIVE_AFTER_SALES_STATUSES, AfterSalesStatus, AfterSalesType
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import ReasonCode
from shoppilot.db.models import AfterSales, DisputeTicket, Order, OrderItem, Sku
from shoppilot.services.idempotency import execute_idempotent
from shoppilot.services.locking import (
    ensure_after_sales_transition,
    ensure_order_unshipped,
    update_with_optimistic_lock,
    versioned_entity,
)

_VALID_REASON_CODES = frozenset(
    {
        "NO_REASON",
        "QUALITY_DEFECT",
        "DAMAGED",
        "WRONG_ITEM",
        "NOT_AS_DESCRIBED",
        "DELAYED",
        "OTHER",
    }
)


def _active_or_refunded() -> ColumnElement[bool]:
    # A successful settlement keeps its refund_id when the case moves to CLOSED.
    return or_(
        AfterSales.status.in_((*ACTIVE_AFTER_SALES_STATUSES, "REFUNDED")),
        AfterSales.refund_id.is_not(None),
    )


def _require_text(*values: str) -> None:
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Expected nonempty text.")


def _receipt(
    key: str, kind: str, entity_id: str, version: int | None = None, detail: str | None = None
) -> MutationResult:
    return MutationResult(
        ok=True,
        idempotency_key=key,
        replayed=False,
        entity_type=kind,
        entity_id=entity_id,
        new_version=version,
        detail=detail,
    )


def update_shipping_address(
    session: Session,
    *,
    idempotency_key: str,
    order_id: str,
    expected_version: int,
    new_address: str,
    recheck: Callable[[], None] | None = None,
) -> MutationResult:
    def action() -> MutationResult:
        _require_text(order_id, new_address)
        order = versioned_entity(session, Order, order_id, expected_version, for_update=True)
        if recheck is not None:
            recheck()
        ensure_order_unshipped(order)
        version = update_with_optimistic_lock(
            session, Order, order_id, expected_version, {"shipping_address": new_address}
        )
        return _receipt(idempotency_key, "order", order_id, version)

    return execute_idempotent(
        session,
        idempotency_key=idempotency_key,
        operation="update_shipping_address",
        payload={
            "order_id": order_id,
            "expected_version": expected_version,
            "new_address": new_address,
            **({"policy_checked": True} if recheck is not None else {}),
        },
        action=action,
    )


def cancel_order(
    session: Session, *, idempotency_key: str, order_id: str, expected_version: int, reason: str
) -> MutationResult:
    def action() -> MutationResult:
        _require_text(order_id, reason)
        order = versioned_entity(session, Order, order_id, expected_version)
        ensure_order_unshipped(order)
        blocking_case = session.scalar(
            select(AfterSales.after_sales_id).where(
                AfterSales.order_id == order_id,
                _active_or_refunded(),
            )
        )
        if blocking_case is not None:
            raise ShopPilotDomainError(
                ErrorCode.INVALID_STATE,
                "Cannot cancel an order with active or refunded after-sales cases.",
            )
        deducted = order.status == "PAID"
        version = update_with_optimistic_lock(
            session,
            Order,
            order_id,
            expected_version,
            {"status": "CANCELLED", "cancel_reason": reason},
        )
        if deducted:
            quantities = (
                select(OrderItem.sku_id, func.sum(OrderItem.qty))
                .where(OrderItem.order_id == order_id)
                .group_by(OrderItem.sku_id)
                .order_by(OrderItem.sku_id)
            )
            for sku_id, qty in session.execute(quantities):
                session.execute(
                    update(Sku)
                    .where(Sku.sku_id == sku_id)
                    .values(available_stock=Sku.available_stock + qty)
                )
        return _receipt(idempotency_key, "order", order_id, version, reason)

    return execute_idempotent(
        session,
        idempotency_key=idempotency_key,
        operation="cancel_order",
        payload={"order_id": order_id, "expected_version": expected_version, "reason": reason},
        action=action,
    )


def _validate_after_sales_inputs(
    after_sales_type: AfterSalesType,
    refund_cents: int,
    shipping_refund_cents: int,
    reason_code: ReasonCode,
    target_sku_id: str | None,
) -> None:
    if type(refund_cents) is not int or refund_cents < 0:
        raise ShopPilotDomainError(
            ErrorCode.VALIDATION_ERROR, "Expected nonnegative integer cents."
        )
    if type(shipping_refund_cents) is not int or shipping_refund_cents < 0:
        raise ShopPilotDomainError(
            ErrorCode.VALIDATION_ERROR, "Expected nonnegative integer shipping refund cents."
        )
    if after_sales_type not in {"REFUND_ONLY", "RETURN_REFUND", "EXCHANGE"}:
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Unknown after-sales type.")
    if reason_code not in _VALID_REASON_CODES:
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Unknown after-sales reason code.")
    if after_sales_type == "EXCHANGE":
        if refund_cents != 0 or shipping_refund_cents != 0:
            raise ShopPilotDomainError(
                ErrorCode.VALIDATION_ERROR, "Exchange requests cannot include cash refunds."
            )
        if target_sku_id is not None:
            _require_text(target_sku_id)
    else:
        if refund_cents == 0:
            raise ShopPilotDomainError(
                ErrorCode.VALIDATION_ERROR, "The item refund must be positive."
            )
        if target_sku_id is not None:
            raise ShopPilotDomainError(
                ErrorCode.VALIDATION_ERROR, "Only exchange requests may specify a target SKU."
            )


def _check_refund_budget(
    session: Session,
    order: Order,
    item: OrderItem,
    goods: int,
    shipping: int,
    *,
    settling_id: str | None = None,
) -> None:
    # The caller holds the order write lock while checking and changing these balances.
    cases = select(AfterSales).where(AfterSales.order_id == order.order_id, _active_or_refunded())
    if settling_id is not None:
        cases = cases.where(AfterSales.after_sales_id != settling_id)
    reserved = line_reserved = used_shipping = 0
    for case in session.scalars(cases.execution_options(populate_existing=True)):
        used_shipping += case.shipping_refund_cents
        if case.status in ACTIVE_AFTER_SALES_STATUSES:
            reserved += case.refund_cents
            if case.item_id == item.item_id:
                line_reserved += case.refund_cents
    settled = (
        session.scalar(
            select(func.sum(OrderItem.refunded_cents)).where(OrderItem.order_id == order.order_id)
        )
        or 0
    )
    if goods + line_reserved + item.refunded_cents > item.unit_price_cents * item.qty:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Refund exceeds item gross price.")
    if goods + reserved + settled > order.paid_cents - order.shipping_cents:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Refund exceeds order goods balance.")
    if shipping + used_shipping > order.shipping_cents:
        raise ShopPilotDomainError(
            ErrorCode.INVALID_STATE, "Refund exceeds order shipping balance."
        )


def create_after_sales_request(
    session: Session,
    *,
    idempotency_key: str,
    order_id: str,
    item_id: str,
    expected_order_version: int,
    after_sales_type: AfterSalesType,
    refund_cents: int,
    reason: str,
    reason_code: ReasonCode = "OTHER",
    target_sku_id: str | None = None,
    shipping_refund_cents: int = 0,
    recheck: Callable[[], None] | None = None,
    quote_confirmation: dict[str, object] | None = None,
) -> MutationResult:
    def action() -> MutationResult:
        _require_text(order_id, item_id, reason)
        _validate_after_sales_inputs(
            after_sales_type, refund_cents, shipping_refund_cents, reason_code, target_sku_id
        )
        order = versioned_entity(session, Order, order_id, expected_order_version, for_update=True)
        if recheck is not None:
            recheck()
        if order.status in {"CREATED", "CANCELLED"}:
            raise ShopPilotDomainError(
                ErrorCode.INVALID_STATE, "Order cannot accept an after-sales request."
            )
        if order.status == "PAID" and after_sales_type in {"RETURN_REFUND", "EXCHANGE"}:
            raise ShopPilotDomainError(
                ErrorCode.INVALID_STATE, "Unshipped orders cannot accept return or exchange."
            )
        update_with_optimistic_lock(session, Order, order_id, expected_order_version, {})
        item = session.scalar(
            select(OrderItem)
            .where(OrderItem.item_id == item_id, OrderItem.order_id == order_id)
            .execution_options(populate_existing=True)
        )
        if item is None:
            raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Item not found on this order.")
        if target_sku_id is not None:
            if session.scalar(select(Sku.sku_id).where(Sku.sku_id == target_sku_id)) is None:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Target SKU not found.")
        in_flight = session.scalars(
            select(AfterSales.after_sales_type).where(
                AfterSales.order_id == order_id,
                AfterSales.item_id == item_id,
                AfterSales.status.in_(ACTIVE_AFTER_SALES_STATUSES),
            )
        ).all()
        physical = {"RETURN_REFUND", "EXCHANGE"}
        if any(kind in physical or after_sales_type in physical for kind in in_flight):
            raise ShopPilotDomainError(
                ErrorCode.INVALID_STATE, "An active after-sales request already covers this item."
            )
        _check_refund_budget(session, order, item, refund_cents, shipping_refund_cents)
        request_id = uuid4().hex
        session.add(
            AfterSales(
                after_sales_id=request_id,
                order_id=order_id,
                item_id=item_id,
                after_sales_type=after_sales_type,
                refund_cents=refund_cents,
                shipping_refund_cents=shipping_refund_cents,
                reason_code=reason_code,
                reason=reason,
                target_sku_id=target_sku_id,
                status="APPLIED",
                version=1,
            )
        )
        return _receipt(idempotency_key, "after_sales", request_id, 1, reason)

    return execute_idempotent(
        session,
        idempotency_key=idempotency_key,
        operation="create_after_sales_request",
        payload={
            "order_id": order_id,
            "item_id": item_id,
            "expected_order_version": expected_order_version,
            "after_sales_type": after_sales_type,
            "refund_cents": refund_cents,
            "shipping_refund_cents": shipping_refund_cents,
            "reason_code": reason_code,
            "reason": reason,
            "target_sku_id": target_sku_id,
            # Even an exchange without a cash quote must replay a policy-checked receipt.
            **({"confirmed_quote": quote_confirmation} if recheck is not None else {}),
        },
        action=action,
    )


def _settle_refund(session: Session, request: AfterSales) -> None:
    order = session.scalars(
        select(Order)
        .where(Order.order_id == request.order_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).one()
    item = session.scalars(
        select(OrderItem)
        .where(OrderItem.item_id == request.item_id)
        .execution_options(populate_existing=True)
    ).one()
    _check_refund_budget(
        session,
        order,
        item,
        request.refund_cents,
        request.shipping_refund_cents,
        settling_id=request.after_sales_id,
    )
    item.refunded_cents += request.refund_cents


def advance_after_sales_status(
    session: Session,
    *,
    idempotency_key: str,
    after_sales_id: str,
    expected_version: int,
    target_status: AfterSalesStatus,
    return_tracking_no: str | None = None,
) -> MutationResult:
    def action() -> MutationResult:
        _require_text(after_sales_id)
        request = versioned_entity(session, AfterSales, after_sales_id, expected_version)
        ensure_after_sales_transition(request, target_status)
        values: dict[str, object] = {"status": target_status}
        if target_status == "RETURNING":
            tracking = (
                return_tracking_no if return_tracking_no is not None else request.return_tracking_no
            )
            if not tracking or not isinstance(tracking, str) or not tracking.strip():
                raise ShopPilotDomainError(
                    ErrorCode.VALIDATION_ERROR, "Return tracking number is required."
                )
            values["return_tracking_no"] = tracking
        elif return_tracking_no is not None and return_tracking_no != request.return_tracking_no:
            raise ShopPilotDomainError(
                ErrorCode.VALIDATION_ERROR, "Set return tracking when sending the item."
            )
        if target_status == "REFUNDED":
            _settle_refund(session, request)
            values["refund_id"] = uuid4().hex
        version = update_with_optimistic_lock(
            session, AfterSales, after_sales_id, expected_version, values
        )
        return _receipt(idempotency_key, "after_sales", after_sales_id, version)

    return execute_idempotent(
        session,
        idempotency_key=idempotency_key,
        operation="advance_after_sales_status",
        payload={
            "after_sales_id": after_sales_id,
            "expected_version": expected_version,
            "target_status": target_status,
            "return_tracking_no": return_tracking_no,
        },
        action=action,
    )


def create_dispute_ticket(
    session: Session,
    *,
    idempotency_key: str,
    user_id: str,
    order_id: str,
    category: str,
    summary: str,
    evidence_refs: Sequence[str],
) -> MutationResult:
    if isinstance(evidence_refs, (str, bytes)) or not isinstance(evidence_refs, Sequence):
        raise ShopPilotDomainError(
            ErrorCode.VALIDATION_ERROR, "Expected a sequence of evidence references."
        )
    refs = list(evidence_refs)

    def action() -> MutationResult:
        _require_text(user_id, order_id, category, summary, *refs)
        owned = session.scalar(
            select(Order.order_id).where(Order.order_id == order_id, Order.user_id == user_id)
        )
        if owned is None:
            raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Order not found for this user.")
        ticket_id = uuid4().hex
        session.add(
            DisputeTicket(
                ticket_id=ticket_id,
                order_id=order_id,
                user_id=user_id,
                category=category,
                summary=summary,
                evidence_refs=refs,
                status="open",
            )
        )
        return _receipt(idempotency_key, "dispute_ticket", ticket_id)

    return execute_idempotent(
        session,
        idempotency_key=idempotency_key,
        operation="create_dispute_ticket",
        payload={
            "order_id": order_id,
            "user_id": user_id,
            "category": category,
            "summary": summary,
            "evidence_refs": refs,
        },
        action=action,
    )
