"""Read-only catalog, order, policy, and pricing projections for the agent."""

from typing import Annotated, Literal

from pydantic import Field

from shoppilot.contracts.common import Cents, Identifier, ReadModel
from shoppilot.contracts.dto import Count, OrderStatus
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import ReasonCode
from shoppilot.contracts.pricing import CheckoutItemInput
from shoppilot.policies import engine
from shoppilot.pricing import checkout, refund
from shoppilot.services import queries_catalog, queries_orders
from shoppilot.tools.base import OrderArgs, Output, ToolContext, UserArgs, define_tool


class SearchArgs(ReadModel):
    query: str | None = None
    category: str | None = None
    shop_id: Identifier | None = None
    min_price_cents: Cents | None = None
    max_price_cents: Cents | None = None
    limit: Count = 20


class SkuArgs(ReadModel):
    sku_id: Identifier


class OrdersArgs(UserArgs):
    status: OrderStatus | None = None
    limit: Count = 20


class EligibilityArgs(OrderArgs):
    action_type: Literal["REFUND_ONLY", "RETURN_REFUND", "EXCHANGE", "CHANGE_ADDRESS"]
    item_id: Identifier | None = None
    reason_code: ReasonCode | None = None
    target_sku_id: Identifier | None = None
    requested_refund_cents: Cents | None = None

    def bound_items(self) -> tuple[str, ...]:
        return (self.item_id,) if self.item_id is not None else ()


class QuoteArgs(OrderArgs):
    item_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    reason_code: ReasonCode

    def bound_items(self) -> tuple[str, ...]:
        return self.item_ids


class DraftArgs(UserArgs):
    items: Annotated[tuple[CheckoutItemInput, ...], Field(min_length=1)]
    coupon_ids: tuple[Identifier, ...] | None = None


def _search(ctx: ToolContext, args: SearchArgs) -> Output:
    products = queries_catalog.search_products(ctx.session, **args.model_dump())
    return {"products": [p.model_dump(mode="json") for p in products]}, None


def _sku(ctx: ToolContext, args: SkuArgs) -> Output:
    sku = queries_catalog.get_sku_detail(ctx.session, args.sku_id)
    if sku is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到商品规格。")
    notice = None
    if sku.available_stock == 0:
        notice = "当前规格缺货。" + (
            "可选择返回的有货规格。" if sku.alternatives else "暂无有货替代规格。"
        )
    return sku.model_dump(mode="json"), notice


def _orders(ctx: ToolContext, args: OrdersArgs) -> Output:
    orders = queries_orders.list_user_orders(
        ctx.session, args.user_id, status=args.status, limit=args.limit
    )
    if orders is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到用户。")
    return {"orders": [o.model_dump(mode="json") for o in orders]}, None


def _order(ctx: ToolContext, args: OrderArgs) -> Output:
    order = queries_orders.get_order_detail(ctx.session, args.order_id)
    if order is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到订单。")
    return order.model_dump(mode="json"), None


def _tracking(ctx: ToolContext, args: OrderArgs) -> Output:
    shipments = queries_orders.get_shipment_tracking(ctx.session, args.order_id)
    if shipments is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到订单。")
    return {"shipments": [s.model_dump(mode="json") for s in shipments]}, None


def _eligibility(ctx: ToolContext, args: EligibilityArgs) -> Output:
    if args.action_type == "CHANGE_ADDRESS":
        if any(
            x is not None
            for x in (
                args.item_id,
                args.reason_code,
                args.target_sku_id,
                args.requested_refund_cents,
            )
        ):
            raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "改地址资格仅需订单。")
        result = engine.check_address_change_eligibility(
            ctx.session, order_id=args.order_id, policy=ctx.policy
        )
    else:
        if args.item_id is None or args.reason_code is None:
            raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "售后资格需要订单子项和原因。")
        if args.action_type == "EXCHANGE":
            if args.target_sku_id is None or args.requested_refund_cents not in (None, 0):
                raise ShopPilotDomainError(
                    ErrorCode.VALIDATION_ERROR, "换货需要目标规格且金额为零。"
                )
            result = engine.check_exchange_eligibility(
                ctx.session,
                order_id=args.order_id,
                item_id=args.item_id,
                reason_code=args.reason_code,
                target_sku_id=args.target_sku_id,
                now=ctx.instant(),
                policy=ctx.policy,
            )
        else:
            if args.target_sku_id is not None:
                raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "现金退款不接受换货目标。")
            result = engine.check_return_eligibility(
                ctx.session,
                order_id=args.order_id,
                item_id=args.item_id,
                reason_code=args.reason_code,
                after_sales_type=args.action_type,
                requested_refund_cents=args.requested_refund_cents,
                now=ctx.instant(),
                policy=ctx.policy,
            )
    return result.model_dump(mode="json"), result.explanation


def _quote(ctx: ToolContext, args: QuoteArgs) -> Output:
    quote = refund.calculate_refund_quote(
        ctx.session,
        order_id=args.order_id,
        item_ids=args.item_ids,
        reason_code=args.reason_code,
        now=ctx.now,
        policy=ctx.policy,
    )
    return quote.model_dump(mode="json"), None


def _price(ctx: ToolContext, args: DraftArgs) -> Output:
    quote = checkout.calculate_final_price(
        ctx.session,
        user_id=args.user_id,
        items=args.items,
        coupon_ids=args.coupon_ids,
        now=ctx.now,
        policy=ctx.policy,
    )
    return quote.model_dump(mode="json"), None if quote.in_stock else "所选规格库存不足。"


def _draft(ctx: ToolContext, args: DraftArgs) -> Output:
    draft = checkout.prepare_checkout_draft(
        ctx.session,
        user_id=args.user_id,
        items=args.items,
        coupon_ids=args.coupon_ids,
        now=ctx.now,
        policy=ctx.policy,
    )
    return draft.model_dump(mode="json"), draft.notice + "禁止代客下单或扣款。"


READ_TOOLS = (
    define_tool(
        "search_products", "read", "按名称、类目、店铺或价格范围查商品。", SearchArgs, _search
    ),
    define_tool(
        "get_sku_stock_and_price", "read", "查询规格价格、库存与有货替代规格。", SkuArgs, _sku
    ),
    define_tool(
        "list_user_orders", "read", "列出用户订单，可按订单状态筛选。", OrdersArgs, _orders
    ),
    define_tool("get_order_detail", "read", "查看订单、子项、运单和售后记录。", OrderArgs, _order),
    define_tool("get_shipment_tracking", "read", "查看订单物流轨迹和异常。", OrderArgs, _tracking),
    define_tool(
        "check_after_sales_eligibility",
        "read",
        "复核退款、换货或改地址资格。",
        EligibilityArgs,
        _eligibility,
    ),
    define_tool(
        "calculate_refund_quote",
        "read",
        "按订单子项与原因核算商品和原运费可退额。",
        QuoteArgs,
        _quote,
    ),
    define_tool("calculate_final_price", "read", "核算商品与优惠券的到手价。", DraftArgs, _price),
    define_tool("prepare_checkout_draft", "read", "生成待买家确认的配单草稿。", DraftArgs, _draft),
)
