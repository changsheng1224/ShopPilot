"""Reject a chat entry the buyer does not own before any checkpoint or model call."""

from sqlalchemy.orm import Session

from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatRequest
from shoppilot.contracts.guardrail import GuardrailDecision
from shoppilot.contracts.task_stack import EntryContext
from shoppilot.guardrails.audit import record_guardrail_audit
from shoppilot.services.queries_catalog import get_product, shop_exists
from shoppilot.services.queries_orders import order_accessible_to

_ORDER_MISS = "未找到会话或订单。"
_PRODUCT_MISS = "未找到商品。"
_SHOP_MISS = "未找到店铺。"


def explicit_order_switch(
    requested: EntryContext | None, accepted: EntryContext | None, saved: object
) -> EntryContext | None:
    """A repeated order page is the stored entry, not a new page the buyer just opened."""
    if (
        requested is None
        or accepted is None
        or accepted.entry_type != "order"
        or not accepted.order_id
    ):
        return None
    previous = _saved_entry(saved)
    if (
        previous is not None
        and previous.entry_type == "order"
        and previous.order_id == accepted.order_id
    ):
        return None
    return accepted


def entry_for_turn(session: Session, request: ChatRequest, saved: object) -> EntryContext | None:
    """Validate this turn's entry. A missing entry keeps the one already stored."""
    entry = request.entry_context if request.entry_context is not None else _saved_entry(saved)
    if entry is None or entry.entry_type == "platform":
        return entry
    if entry.entry_type == "order":
        _require_order(session, request, entry)
        return entry
    if entry.entry_type == "product":
        return _require_product(session, request, entry)
    _require_shop(session, request, entry)
    return entry


def _saved_entry(saved: object) -> EntryContext | None:
    if not isinstance(saved, dict):
        return None
    return EntryContext.model_validate(saved)


def _require_order(session: Session, request: ChatRequest, entry: EntryContext) -> None:
    order_id = entry.order_id
    items = (entry.item_id,) if entry.item_id else ()
    if order_id is None or not order_accessible_to(session, request.user_id, order_id, items):
        _deny(session, request.session_id, entry, _ORDER_MISS)


def _require_product(session: Session, request: ChatRequest, entry: EntryContext) -> EntryContext:
    product = get_product(session, entry.product_id) if entry.product_id else None
    if product is None:
        _deny(session, request.session_id, entry, _PRODUCT_MISS)
    assert product is not None
    sku_ids = {sku.sku_id for sku in product.skus}
    if entry.sku_id is not None and entry.sku_id not in sku_ids:
        _deny(session, request.session_id, entry, _PRODUCT_MISS)
    if entry.shop_id is not None and entry.shop_id != product.shop_id:
        _deny(session, request.session_id, entry, _PRODUCT_MISS)
    if entry.shop_id == product.shop_id:
        return entry
    return entry.model_copy(update={"shop_id": product.shop_id})


def _require_shop(session: Session, request: ChatRequest, entry: EntryContext) -> None:
    if entry.shop_id is None or not shop_exists(session, entry.shop_id):
        _deny(session, request.session_id, entry, _SHOP_MISS)


def _deny(session: Session, session_id: str, entry: EntryContext, message: str) -> None:
    record_guardrail_audit(
        session,
        session_id=session_id,
        decision=GuardrailDecision(
            layer="input",
            allowed=False,
            rule_id="input.entry_ownership",
            violation_type="IDOR",
            latency_ms=0.0,
            fallback_action="safe_template",
        ),
        blocked_content=entry.model_dump(mode="json"),
    )
    raise ShopPilotDomainError(ErrorCode.NOT_FOUND, message)
