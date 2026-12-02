"""Controlled commerce writes. Each successful call commits its own business receipt."""

from collections.abc import Callable, Sequence
from uuid import uuid4

from sqlalchemy import ColumnElement, func, or_, select, update
from sqlalchemy.orm import Session

from shoppilot.contracts.common import Cents, Identifier, MutationResult, ReadModel
from shoppilot.contracts.config import PolicyConfig, load_policy_config
from shoppilot.contracts.dto import (
    ACTIVE_AFTER_SALES_STATUSES,
    AfterSalesStatus,
    AfterSalesType,
    OrderDetailDTO,
)
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import ReasonCode
from shoppilot.db.models import AfterSales, DisputeTicket, Order, OrderItem, Sku
from shoppilot.events.service_tasks import record_after_sales_task, record_dispute_task
from shoppilot.services.idempotency import execute_idempotent
from shoppilot.services.locking import (
    ensure_after_sales_transition,
    ensure_order_unshipped,
    update_with_optimistic_lock,
    versioned_entity,
)
from shoppilot.services.queries_catalog import get_sku_detail
from shoppilot.services.queries_orders import get_order_detail
from shoppilot.services.refund_amounts import (
    address_refund_rule,
    can_exit_before_freight,
    exited_lines,
    freight_only_order,
    order_goods_exposure,
    pending_exit_changes_quote,
    remaining_freight,
    single_item_refundable_cents,
    unresolved_cash_lines,
)


class HumanApprovalOverride(ReadModel):
    """Desk-only waiver for the automatic refund ceiling.

    The AI tool schema has no field for this value. Price conservation stays in force.
    """

    human_agent_id: Identifier
    approval_id: Identifier
    approved_refund_cents: Cents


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


def address_request_payload(
    *, order_id: str, expected_version: int, new_address: str, policy_checked: bool
) -> dict[str, object]:
    return {
        "order_id": order_id,
        "expected_version": expected_version,
        "new_address": new_address,
        **({"policy_checked": True} if policy_checked else {}),
    }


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
        detail = get_order_detail(session, order_id)
        if detail is not None and (rule := address_refund_rule(detail)) is not None:
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, rule)
        version = update_with_optimistic_lock(
            session, Order, order_id, expected_version, {"shipping_address": new_address}
        )
        return _receipt(idempotency_key, "order", order_id, version)

    return execute_idempotent(
        session,
        idempotency_key=idempotency_key,
        operation="update_shipping_address",
        payload=address_request_payload(
            order_id=order_id,
            expected_version=expected_version,
            new_address=new_address,
            policy_checked=recheck is not None,
        ),
        action=action,
    )


def cancel_order(
    session: Session, *, idempotency_key: str, order_id: str, expected_version: int, reason: str
) -> MutationResult:
    def action() -> MutationResult:
        _require_text(order_id, reason)
        order = versioned_entity(session, Order, order_id, expected_version, for_update=True)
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


def _full_line_request(
    session: Session,
    order: OrderDetailDTO,
    item_id: str,
    kind: AfterSalesType,
    reason: ReasonCode,
    goods: int,
    shipping: int,
    policy: PolicyConfig,
) -> bool | None:
    if item_id in exited_lines(order):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "ITEM_ALREADY_RETURNED")
    unknown = unresolved_cash_lines(order)
    if item_id in unknown or (unknown and kind != "EXCHANGE"):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "REFUND_HISTORY_REVIEW")
    if kind == "EXCHANGE":
        return None
    maximum = single_item_refundable_cents(session, order, item_id, policy)
    quality = reason in policy.quality_reason_codes
    freight = remaining_freight(order, {item_id}, quality)
    eligible_cash_line = (order.status == "PAID" and order.shipped_at is None) or (
        order.status in {"DELIVERED", "COMPLETED"} and quality
    )
    whole = kind == "RETURN_REFUND" or (eligible_cash_line and goods == maximum)
    if goods == 0 and not (
        maximum == 0
        and whole
        and (shipping > 0 or can_exit_before_freight(order, item_id, quality))
    ):
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "No qualifying refund amount.")
    if freight_only_order(order) and shipping != freight:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Expected remaining original freight.")
    if shipping and (not whole or shipping > freight):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Original freight is not refundable.")
    if whole and pending_exit_changes_quote(
        session, order, item_id, policy, quality, maximum, freight
    ):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "WAIT_FOR_PENDING_REFUND")
    if (eligible_cash_line or kind == "RETURN_REFUND") and goods > maximum:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Refund exceeds current quote.")
    return whole


def after_sales_request_payload(
    *,
    order_id: str,
    item_id: str,
    expected_order_version: int,
    after_sales_type: AfterSalesType,
    refund_cents: int,
    shipping_refund_cents: int,
    reason_code: ReasonCode,
    reason: str,
    target_sku_id: str | None = None,
    policy_checked: bool,
    quote_confirmation: dict[str, object] | None,
) -> dict[str, object]:
    return {
        "order_id": order_id,
        "item_id": item_id,
        "expected_order_version": expected_order_version,
        "after_sales_type": after_sales_type,
        "refund_cents": refund_cents,
        "shipping_refund_cents": shipping_refund_cents,
        "reason_code": reason_code,
        "reason": reason,
        "target_sku_id": target_sku_id,
        # A checked exchange includes this field even though its cash quote is absent.
        **({"confirmed_quote": quote_confirmation} if policy_checked else {}),
    }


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
    policy: PolicyConfig | None = None,
    human_approval: HumanApprovalOverride | None = None,
    support_session_id: str | None = None,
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
        order_version = update_with_optimistic_lock(
            session, Order, order_id, expected_order_version, {}
        )
        item = session.scalar(
            select(OrderItem)
            .where(OrderItem.item_id == item_id, OrderItem.order_id == order_id)
            .execution_options(populate_existing=True)
        )
        if item is None:
            raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Item not found on this order.")
        if target_sku_id is not None:
            target = get_sku_detail(session, target_sku_id)
            if target is None:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Target SKU not found.")
            if target.available_stock < item.qty:
                raise ShopPilotDomainError(
                    ErrorCode.INSUFFICIENT_STOCK, "Insufficient exchange stock."
                )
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
        detail = get_order_detail(session, order_id)
        assert detail is not None  # The caller holds the existing order's write lock.
        config = policy or load_policy_config()
        over_auto_limit = after_sales_type != "EXCHANGE" and (
            order_goods_exposure(detail) + refund_cents > config.auto_refund_max_cents
        )
        if over_auto_limit and human_approval is None:
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "REFUND_ABOVE_LIMIT")
        if (
            human_approval is not None
            and human_approval.approved_refund_cents != refund_cents
        ):
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "人工审批金额与提交金额不一致。")
        full_line = _full_line_request(
            session,
            detail,
            item_id,
            after_sales_type,
            reason_code,
            refund_cents,
            shipping_refund_cents,
            config,
        )
        if in_flight and (
            full_line
            or any(
                c.item_id == item_id and c.removes_line and c.status in ACTIVE_AFTER_SALES_STATUSES
                for c in detail.after_sales
            )
        ):
            raise ShopPilotDomainError(
                ErrorCode.INVALID_STATE, "An existing request covers this line."
            )
        request_id = uuid4().hex
        session.add(
            AfterSales(
                after_sales_id=request_id,
                order_id=order_id,
                item_id=item_id,
                after_sales_type=after_sales_type,
                full_line_refund=full_line,
                refund_cents=refund_cents,
                shipping_refund_cents=shipping_refund_cents,
                reason_code=reason_code,
                reason=reason,
                target_sku_id=target_sku_id,
                status="APPLIED",
                version=1,
            )
        )
        record_after_sales_task(
            session,
            user_id=order.user_id,
            order_id=order_id,
            item_id=item_id,
            after_sales_id=request_id,
            after_sales_type=after_sales_type,
            status="APPLIED",
            order_version=order_version,
            support_session_id=support_session_id,
        )
        return _receipt(idempotency_key, "after_sales", request_id, 1, reason)

    return execute_idempotent(
        session,
        idempotency_key=idempotency_key,
        operation="create_after_sales_request",
        payload=after_sales_request_payload(
            order_id=order_id,
            item_id=item_id,
            expected_order_version=expected_order_version,
            after_sales_type=after_sales_type,
            refund_cents=refund_cents,
            shipping_refund_cents=shipping_refund_cents,
            reason_code=reason_code,
            reason=reason,
            target_sku_id=target_sku_id,
            policy_checked=recheck is not None,
            quote_confirmation=quote_confirmation,
        ),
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
    if request.full_line_refund is None:
        # Pre-migration cases have no trustworthy application-time quote. A pending
        # physical return may have been priced using another unsettled return.
        if request.after_sales_type == "REFUND_ONLY":
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "REFUND_HISTORY_REVIEW")
        if order.applied_promotions and request.after_sales_type == "RETURN_REFUND":
            detail = get_order_detail(session, order.order_id)
            assert detail is not None
            history = tuple(
                c for c in detail.after_sales if c.after_sales_id != request.after_sales_id
            )
            before = detail.model_copy(update={"after_sales": history})
            config = load_policy_config()
            safe_goods = single_item_refundable_cents(session, before, item.item_id, config)
            if request.refund_cents > safe_goods or unresolved_cash_lines(before):
                raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "REFUND_HISTORY_REVIEW")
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
    support_session_id: str | None = None,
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
        order = session.get(Order, request.order_id, populate_existing=True)
        if order is None:
            raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Order not found.")
        record_after_sales_task(
            session,
            user_id=order.user_id,
            order_id=request.order_id,
            item_id=request.item_id,
            after_sales_id=after_sales_id,
            after_sales_type=request.after_sales_type,
            status=target_status,
            order_version=order.version,
            support_session_id=support_session_id,
            refunded=target_status == "REFUNDED" or request.refund_id is not None,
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
    support_session_id: str | None = None,
) -> MutationResult:
    if isinstance(evidence_refs, (str, bytes)) or not isinstance(evidence_refs, Sequence):
        raise ShopPilotDomainError(
            ErrorCode.VALIDATION_ERROR, "Expected a sequence of evidence references."
        )
    refs = list(evidence_refs)

    def action() -> MutationResult:
        _require_text(user_id, order_id, category, summary, *refs)
        statement = select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
        if category == "expedite_shipment":
            statement = statement.with_for_update()
        owned = session.scalar(statement.execution_options(populate_existing=True))
        if owned is None:
            raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Order not found for this user.")
        if category == "expedite_shipment":
            ensure_order_unshipped(owned)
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
        record_dispute_task(
            session,
            user_id=user_id,
            order_id=order_id,
            ticket_id=ticket_id,
            category=category,
            order_version=owned.version,
            support_session_id=support_session_id,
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
