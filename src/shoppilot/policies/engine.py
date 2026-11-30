"""Eligibility decisions backed by commerce service projections."""

from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import ConfigDict, validate_call
from sqlalchemy.orm import Session

from shoppilot.contracts.common import Cents, Identifier
from shoppilot.contracts.config import PolicyConfig, load_policy_config
from shoppilot.contracts.dto import (
    ACTIVE_AFTER_SALES_STATUSES,
    AfterSalesType,
    OrderDetailDTO,
    OrderItemDTO,
    SkuDetailDTO,
)
from shoppilot.contracts.policy import EligibilityResult, PolicyDecision, ReasonCode
from shoppilot.services.queries_catalog import get_sku_detail
from shoppilot.services.queries_orders import get_order_detail
from shoppilot.services.refund_amounts import single_item_refundable_cents

type Facts = dict[str, object]


def _result(
    decision: PolicyDecision, rule: str, explanation: str, facts: Facts
) -> EligibilityResult:
    return EligibilityResult(
        eligible=decision == "allow",
        decision=decision,
        policy_rule_id=rule,
        explanation=explanation,
        facts=facts,
    )


def _state_rule(
    order: OrderDetailDTO, kind: AfterSalesType, facts: Facts
) -> EligibilityResult | None:
    if order.status in {"DELIVERED", "COMPLETED"}:
        if order.delivered_at is None:
            facts["delivered_at"] = None
            return _result(
                "require_human", "MISSING_DELIVERY_TIMESTAMP", "缺少签收时间，需核实。", facts
            )
        return None
    if order.status == "PAID" and kind == "REFUND_ONLY" and order.shipped_at is None:
        return None
    if order.status == "SHIPPED" and kind == "REFUND_ONLY":
        facts["shipments"] = {s.tracking_no: s.anomaly for s in order.shipments}
        if not order.shipments or any(s.anomaly != "none" for s in order.shipments):
            return _result("require_human", "SHIPMENT_REVIEW", "需人工核实在途物流。", facts)
        return _result("deny", "NORMAL_TRANSIT", "包裹正常在途，可拒收或签收后申请退货。", facts)
    return _result("deny", "ORDER_STATE", "订单当前状态无法申请此类售后。", facts)


def _product_and_time_rule(
    order: OrderDetailDTO,
    sku: SkuDetailDTO,
    kind: AfterSalesType,
    reason: ReasonCode,
    now: datetime,
    policy: PolicyConfig,
    facts: Facts,
) -> EligibilityResult | None:
    quality = reason in policy.quality_reason_codes
    facts.update(category=sku.category, return_policy_tag=sku.return_policy_tag)
    if not quality and (
        sku.return_policy_tag in policy.non_returnable_tags
        or sku.category in policy.non_returnable_categories
    ):
        return _result("deny", "NON_RETURNABLE_PRODUCT", "商品不适用该原因的退换政策。", facts)
    if order.status in {"DELIVERED", "COMPLETED"} and order.delivered_at is not None:
        elapsed = now - order.delivered_at
        window = timedelta(days=policy.return_window_days)
        facts.update(
            delivered_at=order.delivered_at.isoformat(),
            elapsed_seconds=elapsed.total_seconds(),
            remaining_seconds=max(0.0, (window - elapsed).total_seconds()),
            return_window_days=policy.return_window_days,
            quality_warranty_days=policy.quality_warranty_days,
        )
        if elapsed < timedelta(0):
            return _result(
                "require_human", "FUTURE_DELIVERY_TIMESTAMP", "签收时间晚于核验时间。", facts
            )
        if kind == "REFUND_ONLY" and reason == "NO_REASON":
            return _result("deny", "RETURN_REQUIRED", "签收后无理由退款须申请退货退款。", facts)
        if elapsed > window:
            if quality and elapsed <= timedelta(days=policy.quality_warranty_days):
                return _result(
                    "require_human", "QUALITY_WARRANTY_REVIEW", "质保窗内需人工复核。", facts
                )
            return _result("deny", "RETURN_WINDOW_EXPIRED", "已超过适用的售后期限。", facts)
        if kind == "REFUND_ONLY" and not quality:
            return _result(
                "require_human", "DELIVERED_REFUND_REVIEW", "签收后仅退款原因需核实。", facts
            )
    if reason in policy.human_review_reason_codes:
        return _result("require_human", "DISPUTED_REASON", "申请原因需要人工复核。", facts)
    return None


def _exchange_rule(
    session: Session, item: OrderItemDTO, sku: SkuDetailDTO, target_id: str, facts: Facts
) -> EligibilityResult:
    target = sku if target_id == sku.sku_id else get_sku_detail(session, target_id)
    if target is None:
        return _result("deny", "TARGET_NOT_FOUND", "换货目标规格不存在。", facts)
    facts.update(
        product_id=sku.product_id,
        target_product_id=target.product_id,
        available_stock=target.available_stock,
        target_price_cents=target.price_cents,
        order_unit_price_cents=item.unit_price_cents,
    )
    if target.product_id != sku.product_id:
        return _result("deny", "DIFFERENT_PRODUCT", "换货目标须属于原商品。", facts)
    if target.available_stock == 0:
        facts["alternative_sku_ids"] = [s.sku_id for s in target.alternatives]
        return _result("deny", "TARGET_OUT_OF_STOCK", "目标规格无库存，请选择有货规格。", facts)
    if target.price_cents != item.unit_price_cents:
        return _result(
            "require_human", "EXCHANGE_PRICE_DIFFERENCE", "换货存在价差，需人工处理。", facts
        )
    return _result("allow", "EXCHANGE_ELIGIBLE", "目标规格同价有货，可申请换货。", facts)


def _assess(
    session: Session,
    order_id: str,
    item_id: str,
    kind: AfterSalesType,
    reason: ReasonCode,
    now: datetime,
    policy: PolicyConfig,
    requested: int | None = None,
    target_id: str | None = None,
) -> EligibilityResult:
    instant = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)
    facts: Facts = dict(
        order_id=order_id,
        item_id=item_id,
        after_sales_type=kind,
        reason_code=reason,
        checked_at=instant.isoformat(),
    )
    if target_id is not None:
        facts["target_sku_id"] = target_id
    order = get_order_detail(session, order_id)
    if order is None:
        return _result("deny", "ORDER_NOT_FOUND", "订单不存在。", facts)
    facts.update(order_status=order.status, order_version=order.version)
    item = next((line for line in order.items if line.item_id == item_id), None)
    if item is None:
        return _result("deny", "ITEM_NOT_ON_ORDER", "订单中没有该子项。", facts)
    facts["sku_id"] = item.sku_id
    state_result = _state_rule(order, kind, facts)
    if state_result is not None:
        return state_result
    for case in order.after_sales:
        if case.item_id == item_id and case.status in ACTIVE_AFTER_SALES_STATUSES:
            facts.update(after_sales_id=case.after_sales_id, after_sales_status=case.status)
            return _result("deny", "ITEM_AFTER_SALES_ACTIVE", "该子项已有在途售后单。", facts)
    sku = get_sku_detail(session, item.sku_id)
    if sku is None:
        return _result("deny", "SKU_NOT_FOUND", "订单规格不存在。", facts)
    restriction = _product_and_time_rule(order, sku, kind, reason, instant, policy, facts)
    if restriction is not None:
        return restriction
    if target_id is not None:
        return _exchange_rule(session, item, sku, target_id, facts)
    amount = requested
    if amount is None:
        amount = single_item_refundable_cents(session, order, item_id, policy)
    facts.update(
        refund_cents=amount,
        amount_source="single_item_quote" if requested is None else "requested",
        auto_refund_max_cents=policy.auto_refund_max_cents,
    )
    if amount == 0:
        return _result("deny", "NO_REFUND_AMOUNT", "商品可申请退款金额为零。", facts)
    if amount > policy.auto_refund_max_cents:
        return _result("require_human", "REFUND_ABOVE_LIMIT", "商品退款额超过自动审批上限。", facts)
    return _result("allow", "REFUND_ELIGIBLE", "符合本次退款资格。", facts)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def check_return_eligibility(
    session: Session,
    *,
    order_id: Identifier,
    item_id: Identifier,
    after_sales_type: Literal["REFUND_ONLY", "RETURN_REFUND"],
    reason_code: ReasonCode,
    now: datetime,
    requested_refund_cents: Cents | None = None,
    policy: PolicyConfig | None = None,
) -> EligibilityResult:
    return _assess(
        session,
        order_id,
        item_id,
        after_sales_type,
        reason_code,
        now,
        policy or load_policy_config(),
        requested=requested_refund_cents,
    )


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def check_exchange_eligibility(
    session: Session,
    *,
    order_id: Identifier,
    item_id: Identifier,
    target_sku_id: Identifier,
    reason_code: ReasonCode,
    now: datetime,
    policy: PolicyConfig | None = None,
) -> EligibilityResult:
    return _assess(
        session,
        order_id,
        item_id,
        "EXCHANGE",
        reason_code,
        now,
        policy or load_policy_config(),
        target_id=target_sku_id,
    )


def check_address_change_eligibility(
    session: Session, *, order_id: str, policy: PolicyConfig | None = None
) -> EligibilityResult:
    facts: Facts = {"order_id": order_id}
    order = get_order_detail(session, order_id)
    if order is None:
        return _result("deny", "ORDER_NOT_FOUND", "订单不存在。", facts)
    facts.update(
        order_status=order.status,
        order_version=order.version,
        shipped_at=order.shipped_at.isoformat() if order.shipped_at else None,
    )
    if order.status not in {"CREATED", "PAID"} or order.shipped_at is not None:
        return _result("deny", "ADDRESS_NOT_EDITABLE", "仅未发货开放订单可修改地址。", facts)
    for case in order.after_sales:
        if case.status in ACTIVE_AFTER_SALES_STATUSES:
            facts.update(after_sales_id=case.after_sales_id, after_sales_status=case.status)
            return _result("deny", "ORDER_AFTER_SALES_ACTIVE", "订单已有在途售后。", facts)
    return _result("allow", "ADDRESS_EDITABLE", "订单尚未发货，可修改地址。", facts)
