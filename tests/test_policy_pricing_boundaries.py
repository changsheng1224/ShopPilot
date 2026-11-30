"""Cross-service boundary cases exercised through the agent-facing catalog."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.config import load_policy_config
from shoppilot.contracts.dto import AfterSalesStatus
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.policy import RefundQuote
from shoppilot.contracts.pricing import CheckoutDraft
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.services.mutations import advance_after_sales_status
from shoppilot.services.queries_orders import get_order_detail
from shoppilot.tools import ToolContext, invoke_tool


@pytest.fixture
def ctx(db_session: Session) -> ToolContext:
    seed = reset_and_load_seed(
        db_session, builtin_seed_path(BuiltinSeed.POLICY_PRICING), Settings(env="test")
    )
    return ToolContext(db_session, now=seed.anchor_time, actor_user_id="buyer")


@pytest.mark.parametrize(
    "order,offset,reason,action,extra,rule,decision",
    [
        ("inside", 0, "NO_REASON", "RETURN_REFUND", {}, "REFUND_ELIGIBLE", "allow"),
        ("inside", 60, "NO_REASON", "RETURN_REFUND", {}, "REFUND_ELIGIBLE", "allow"),
        ("outside", 0, "NO_REASON", "RETURN_REFUND", {}, "RETURN_WINDOW_EXPIRED", "deny"),
        ("outside", 0, "DAMAGED", "RETURN_REFUND", {}, "QUALITY_WARRANTY_REVIEW", "require_human"),
        (
            "outside",
            8 * 1440 - 1,
            "DAMAGED",
            "RETURN_REFUND",
            {},
            "QUALITY_WARRANTY_REVIEW",
            "require_human",
        ),
        ("outside", 8 * 1440, "DAMAGED", "RETURN_REFUND", {}, "RETURN_WINDOW_EXPIRED", "deny"),
        ("digital", 0, "NO_REASON", "RETURN_REFUND", {}, "NON_RETURNABLE_PRODUCT", "deny"),
        ("digital", 0, "DAMAGED", "RETURN_REFUND", {}, "REFUND_ELIGIBLE", "allow"),
        ("large", 0, "DAMAGED", "REFUND_ONLY", {}, "REFUND_ABOVE_LIMIT", "require_human"),
        (
            "large",
            0,
            "DAMAGED",
            "REFUND_ONLY",
            {"requested_refund_cents": 20000},
            "REFUND_ELIGIBLE",
            "allow",
        ),
        ("inside", 0, "NO_REASON", "REFUND_ONLY", {}, "RETURN_REQUIRED", "deny"),
        ("pending", 0, "DAMAGED", "RETURN_REFUND", {}, "ITEM_AFTER_SALES_ACTIVE", "deny"),
        ("paid", 0, "DAMAGED", "RETURN_REFUND", {}, "ORDER_STATE", "deny"),
    ],
)
def test_eligibility(
    ctx: ToolContext,
    order: str,
    offset: int,
    reason: str,
    action: str,
    extra: dict[str, object],
    rule: str,
    decision: str,
) -> None:
    instant = ctx.instant() + timedelta(minutes=offset)
    result = invoke_tool(
        replace(ctx, now=instant),
        "check_after_sales_eligibility",
        {
            "order_id": order,
            "item_id": order + "-a",
            "action_type": action,
            "reason_code": reason,
            **extra,
        },
    )
    assert result.ok and (result.facts["decision"], result.facts["policy_rule_id"]) == (
        decision,
        rule,
    )


@pytest.mark.parametrize(
    "user,basket,chosen,payable,applied",
    [
        ("member", [("white", 3)], None, 21850, ("vip-lighting", "vip-threshold")),
        ("member", [("white", 3)], [], 28500, ()),
        ("buyer", [("white", 3)], None, 30000, ()),
        (
            "member",
            [("white", 3), ("wire", 1)],
            ["vip-threshold", "vip-lighting", "vip-cables"],
            26125,
            ("vip-cables", "vip-lighting", "vip-threshold"),
        ),
        ("member", [("penny", 1)], ["vip-market"], 0, ("vip-market",)),
    ],
)
def test_checkout_layers(
    ctx: ToolContext,
    user: str,
    basket: list[tuple[str, int]],
    chosen: list[str] | None,
    payable: int,
    applied: tuple[str, ...],
) -> None:
    args: dict[str, object] = {
        "user_id": user,
        "items": [{"sku_id": k, "qty": q} for k, q in basket],
    }
    if chosen is not None:
        args["coupon_ids"] = chosen
    result = invoke_tool(replace(ctx, actor_user_id=user), "prepare_checkout_draft", args)
    assert result.ok, result.policy_notice
    quote = CheckoutDraft.model_validate(result.facts).quote
    assert (quote.final_payable_cents, quote.selected_coupon_ids) == (payable, applied)
    assert quote.original_total_cents - quote.discount_total_cents == payable


@pytest.mark.parametrize(
    "sku,qty,coupons,instant,refusal",
    [
        ("white", 3, ["vip-lighting", "vip-market"], None, "Conflicting coupon groups"),
        ("white", 3, ["vip-threshold", "vip-high-min"], None, "after discounts"),
        ("wire", 1, ["vip-lighting"], None, "Shop not represented"),
        ("key", 1, ["vip-lighting"], None, "Category not represented"),
        ("white", 3, ["used-lighting"], None, "already redeemed"),
        ("white", 3, ["lighting"], None, "not held"),
        ("white", 3, ["vip-market", "vip-market"], None, "Duplicate coupon instance"),
        ("white", 3, ["vip-lighting", "vip-high-min"], None, "Too many coupons"),
        ("white", 3, ["vip-lighting"], datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC), "validity"),
        ("white", 3, ["vip-lighting"], datetime(2026, 2, 1, tzinfo=UTC), "validity"),
    ],
)
def test_explicit_coupon_refusal(
    ctx: ToolContext, sku: str, qty: int, coupons: list[str], instant: datetime | None, refusal: str
) -> None:
    result = invoke_tool(
        replace(ctx, actor_user_id="member", now=instant or ctx.now),
        "prepare_checkout_draft",
        {"user_id": "member", "items": [{"sku_id": sku, "qty": qty}], "coupon_ids": coupons},
    )
    assert result.error_code == ErrorCode.VALIDATION_ERROR
    assert result.policy_notice and refusal in result.policy_notice


def test_shortage_keeps_alternative_without_creating_draft(ctx: ToolContext) -> None:
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = invoke_tool(
        ctx,
        "prepare_checkout_draft",
        {
            "user_id": "buyer",
            "items": [{"sku_id": "black", "qty": 1}, {"sku_id": "wire", "qty": 2}],
        },
    )
    assert result.error_code == ErrorCode.INSUFFICIENT_STOCK and "draft_id" not in result.facts
    shortages = result.facts["out_of_stock_items"]
    assert isinstance(shortages, list) and [
        (s["sku_id"], [a["sku_id"] for a in s["alternatives"]]) for s in shortages
    ] == [("black", ["white"])]
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def _quote(ctx: ToolContext, order: str, item: str, reason: str = "DAMAGED") -> RefundQuote:
    result = invoke_tool(
        ctx,
        "calculate_refund_quote",
        {"order_id": order, "item_ids": [item], "reason_code": reason},
    )
    assert result.ok, result.policy_notice
    return RefundQuote.model_validate(result.facts)


def _request(
    q: RefundQuote, amount: int, key: str, kind: str = "RETURN_REFUND"
) -> dict[str, object]:
    return {
        "order_id": q.order_id,
        "item_id": q.item_ids[0],
        "expected_order_version": q.order_version,
        "reason_code": q.reason_code,
        "reason": "售后演练",
        "after_sales_type": kind,
        "refund_cents": amount,
        "shipping_refund_cents": q.shipping_refund_cents,
        "quote": q.model_dump(mode="json"),
        "idempotency_key": key,
    }


def _settle(ctx: ToolContext, args: dict[str, object], *, physical: bool) -> None:
    result = invoke_tool(ctx, "create_after_sales_request", args)
    assert result.ok, result.policy_notice
    rid = MutationResult.model_validate(result.facts).entity_id
    steps: tuple[AfterSalesStatus, ...] = (
        ("APPROVED", "RETURNING", "RECEIVED", "REFUNDED") if physical else ("APPROVED", "REFUNDED")
    )
    for version, step in enumerate(steps, 1):
        advance_after_sales_status(
            ctx.session,
            after_sales_id=rid,
            expected_version=version,
            target_status=step,
            idempotency_key=f"{rid}-{step}",
            return_tracking_no=rid if step == "RETURNING" else None,
        )


@pytest.mark.parametrize(
    "order,clawback,expected,shipping",
    [
        ("thirds", False, (3334, 3333, 3333), 0),
        ("bundle", True, (5000, 10000, 10000), 600),
        ("bundle", False, (8334, 8333, 8333), 600),
        ("cent", True, (1,), 0),
    ],
)
def test_all_lines_settle_to_total_paid(
    ctx: ToolContext, order: str, clawback: bool, expected: tuple[int, ...], shipping: int
) -> None:
    ctx = replace(
        ctx,
        policy=load_policy_config().model_copy(update={"clawback_broken_full_reduction": clawback}),
    )
    for i, amount in enumerate(expected):
        item = order + "-" + "abc"[i]
        q = _quote(ctx, order, item)
        assert (q.max_refundable_cents, q.shipping_refund_cents) == (
            amount,
            shipping if i == len(expected) - 1 else 0,
        )
        _settle(ctx, _request(q, amount, item), physical=True)
    detail = get_order_detail(ctx.session, order)
    assert detail and tuple(i.refunded_cents for i in detail.items) == expected
    assert (
        sum(expected) + sum(a.shipping_refund_cents for a in detail.after_sales if a.refund_id)
        == detail.paid_cents
    )


def test_partial_refunds_reserve_and_settle_last_cent(ctx: ToolContext) -> None:
    q = _quote(ctx, "inside", "inside-a")
    _settle(ctx, _request(q, 9999, "partial", "REFUND_ONLY"), physical=False)
    last = _quote(ctx, "inside", "inside-a")
    assert last.max_refundable_cents == 1
    over = invoke_tool(ctx, "create_after_sales_request", _request(last, 2, "last", "REFUND_ONLY"))
    assert over.error_code == ErrorCode.INVALID_STATE
    _settle(ctx, _request(last, 1, "last", "REFUND_ONLY"), physical=False)
    assert _quote(ctx, "inside", "inside-a").max_refundable_cents == 0


@pytest.mark.parametrize(
    "order,reason,amount,rule",
    [
        ("outside", "NO_REASON", 100, "RETURN_WINDOW_EXPIRED"),
        ("digital", "NO_REASON", 100, "NON_RETURNABLE_PRODUCT"),
        ("large", "DAMAGED", 20001, "REFUND_ABOVE_LIMIT"),
        ("pending", "DAMAGED", 1, "ITEM_AFTER_SALES_ACTIVE"),
    ],
)
def test_direct_write_cannot_override_policy(
    ctx: ToolContext, order: str, reason: str, amount: int, rule: str
) -> None:
    q = _quote(ctx, order, order + "-a", reason)
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = invoke_tool(ctx, "create_after_sales_request", _request(q, amount, "blocked"))
    assert not result.ok and result.error_code == ErrorCode.INVALID_STATE
    if order == "pending":
        # A pending physical return already consumes the refundable amount.
        assert q.max_refundable_cents == 0
    else:
        assert result.facts["policy_rule_id"] == rule
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_forged_quote_cannot_claim_key_but_exact_retry_replays(ctx: ToolContext) -> None:
    q = _quote(ctx, "inside", "inside-a")
    args = _request(q, 1000, "same")
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    altered = invoke_tool(
        ctx,
        "create_after_sales_request",
        {**args, "quote": {**q.model_dump(mode="json"), "quote_hash": "altered"}},
    )
    assert not altered.ok and export_db_snapshot(ctx.session, include_idempotency=True) == before
    first = invoke_tool(ctx, "create_after_sales_request", args)
    after = export_db_snapshot(ctx.session, include_idempotency=True)
    replay = invoke_tool(replace(ctx, now=q.expires_at), "create_after_sales_request", args)
    assert first.ok and replay.ok and replay.facts["replayed"]
    assert first.facts["entity_id"] == replay.facts["entity_id"]
    assert export_db_snapshot(ctx.session, include_idempotency=True) == after


def test_shipped_address_recheck_is_read_only_on_failure(ctx: ToolContext) -> None:
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = invoke_tool(
        ctx,
        "update_shipping_address",
        {
            "order_id": "inside",
            "new_address": "演练新址",
            "idempotency_key": "address",
            "expected_version": 1,
        },
    )
    assert not result.ok and result.facts["policy_rule_id"] == "ADDRESS_NOT_EDITABLE"
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before
