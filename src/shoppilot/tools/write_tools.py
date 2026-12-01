"""Confirmed commerce operations with policy checks inside the idempotent write."""

from typing import Annotated

from pydantic import Field, StrictInt

from shoppilot.contracts.common import Cents, Identifier
from shoppilot.contracts.dto import AfterSalesType
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import EligibilityResult, ReasonCode, RefundQuote
from shoppilot.policies.engine import (
    check_address_change_eligibility,
    check_exchange_eligibility,
    check_return_eligibility,
)
from shoppilot.pricing.refund import verify_refund_quote
from shoppilot.services import mutations
from shoppilot.tools.base import (
    OrderArgs,
    Output,
    PolicyRefusal,
    ToolContext,
    UserArgs,
    define_tool,
)

type Version = Annotated[StrictInt, Field(ge=1)]


class WriteOrderArgs(OrderArgs):
    idempotency_key: Identifier


class AddressArgs(WriteOrderArgs):
    expected_version: Version
    new_address: Identifier


class CancelArgs(WriteOrderArgs):
    expected_version: Version
    reason: Identifier


class AfterSalesArgs(WriteOrderArgs):
    item_id: Identifier
    expected_order_version: Version
    after_sales_type: AfterSalesType
    reason: Identifier
    reason_code: ReasonCode
    refund_cents: Cents
    shipping_refund_cents: Cents = 0
    target_sku_id: Identifier | None = None
    quote: RefundQuote | None = None

    def bound_items(self) -> tuple[str, ...]:
        return (self.item_id,)


class RegistrationProposal(OrderArgs, UserArgs):
    summary: Identifier
    evidence_refs: tuple[Identifier, ...]


class CancelProposal(OrderArgs):
    reason: Identifier


class ExpediteArgs(RegistrationProposal):
    idempotency_key: Identifier


class TicketArgs(ExpediteArgs):
    category: Identifier


def _allow(result: EligibilityResult) -> None:
    if result.decision != "allow":
        raise PolicyRefusal(result)


def _address(ctx: ToolContext, args: AddressArgs) -> Output:
    def recheck() -> None:
        _allow(
            check_address_change_eligibility(ctx.session, order_id=args.order_id, policy=ctx.policy)
        )

    result = mutations.update_shipping_address(
        ctx.session,
        order_id=args.order_id,
        idempotency_key=args.idempotency_key,
        expected_version=args.expected_version,
        new_address=args.new_address,
        recheck=recheck,
    )
    return result.model_dump(mode="json"), None


def _cancel(ctx: ToolContext, args: CancelArgs) -> Output:
    # The mutation checks shipment and blocking cases in the same transaction as cancellation.
    result = mutations.cancel_order(ctx.session, **args.model_dump())
    return result.model_dump(mode="json"), None


def _check_after_sales(ctx: ToolContext, args: AfterSalesArgs) -> None:
    now = ctx.instant()
    if args.after_sales_type == "EXCHANGE":
        if (
            args.target_sku_id is None
            or args.quote is not None
            or args.refund_cents
            or args.shipping_refund_cents
        ):
            raise ShopPilotDomainError(
                ErrorCode.VALIDATION_ERROR, "换货仅接受目标规格和零现金金额。"
            )
        _allow(
            check_exchange_eligibility(
                ctx.session,
                order_id=args.order_id,
                item_id=args.item_id,
                target_sku_id=args.target_sku_id,
                reason_code=args.reason_code,
                now=now,
                policy=ctx.policy,
            )
        )
        return
    quote = args.quote
    if quote is None or args.target_sku_id is not None:
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "退款需要单件报价。")
    if (
        quote.order_id != args.order_id
        or quote.item_ids != (args.item_id,)
        or quote.reason_code != args.reason_code
        or quote.order_version != args.expected_order_version
    ):
        raise ShopPilotDomainError(
            ErrorCode.INVALID_STATE, "报价与申请的订单、版本、子项或原因不符。"
        )
    verify_refund_quote(ctx.session, quote, now=now, policy=ctx.policy)
    if (
        args.refund_cents > quote.max_refundable_cents
        or args.shipping_refund_cents > quote.shipping_refund_cents
    ):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "申请金额超过商品或原运费可退上限。")
    decision = check_return_eligibility(
        ctx.session,
        order_id=args.order_id,
        item_id=args.item_id,
        after_sales_type=args.after_sales_type,
        reason_code=args.reason_code,
        now=now,
        requested_refund_cents=args.refund_cents,
        policy=ctx.policy,
    )
    _allow(decision)
    if args.shipping_refund_cents and args.after_sales_type == "REFUND_ONLY":
        if args.refund_cents != quote.max_refundable_cents:
            raise ShopPilotDomainError(
                ErrorCode.INVALID_STATE, "仅退款须退足整行报价才能退原运费。"
            )


def _after_sales(ctx: ToolContext, args: AfterSalesArgs) -> Output:
    result = mutations.create_after_sales_request(
        ctx.session,
        **args.model_dump(exclude={"quote"}),
        recheck=lambda: _check_after_sales(ctx, args),
        policy=ctx.policy,
        quote_confirmation=args.quote.model_dump(mode="json") if args.quote else None,
        support_session_id=ctx.support_session_id,
    )
    return result.model_dump(mode="json"), None


def _ticket(ctx: ToolContext, args: TicketArgs) -> Output:
    if args.category == "expedite_shipment":
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "催发货请使用履约登记工具。")
    result = mutations.create_dispute_ticket(
        ctx.session, **args.model_dump(), support_session_id=ctx.support_session_id
    )
    return result.model_dump(mode="json"), None


def _expedite(ctx: ToolContext, args: ExpediteArgs) -> Output:
    result = mutations.create_dispute_ticket(
        ctx.session,
        category="expedite_shipment",
        support_session_id=ctx.support_session_id,
        **args.model_dump(),
    )
    return result.model_dump(mode="json"), None


WRITE_TOOLS = (
    define_tool(
        "register_expedite_shipment",
        "write",
        "为未发货订单登记催发货。",
        ExpediteArgs,
        _expedite,
    ),
    define_tool(
        "update_shipping_address",
        "write",
        "复核未发货订单的改址资格并更新地址。",
        AddressArgs,
        _address,
    ),
    define_tool(
        "cancel_order", "write", "取消未发货且无在途或已退款售后的订单。", CancelArgs, _cancel
    ),
    define_tool(
        "create_after_sales_request",
        "write",
        "按已确认的单件退款报价或目标规格申请售后。",
        AfterSalesArgs,
        _after_sales,
    ),
    define_tool(
        "escalate_to_human_ticket",
        "write",
        "为用户的订单创建争议或人工转接工单。",
        TicketArgs,
        _ticket,
    ),
)
