from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import update
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.policy import RefundQuote
from shoppilot.db.models import AfterSales, DisputeTicket, Order, OrderItem, Sku
from shoppilot.db.seeder import demo_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.services.mutations import create_after_sales_request
from shoppilot.tools import ToolCatalog, ToolContext, invoke_tool, list_tools, select_tools

NOW = datetime(2026, 1, 15, 12, tzinfo=UTC)
ORDER = "recent-delivery"
ITEM = "recent-headset"
READS = {
    "search_products",
    "get_sku_stock_and_price",
    "list_user_orders",
    "get_order_detail",
    "get_shipment_tracking",
    "check_after_sales_eligibility",
    "calculate_refund_quote",
    "calculate_final_price",
    "prepare_checkout_draft",
}
WRITES = {
    "create_after_sales_request",
    "register_expedite_shipment",
    "cancel_order",
    "update_shipping_address",
    "escalate_to_human_ticket",
}


@pytest.fixture
def ctx(db_session: Session) -> ToolContext:
    reset_and_load_seed(db_session, demo_seed_path(), Settings(env="test"))
    return ToolContext(db_session, now=NOW, actor_user_id="buyer")


def quote(ctx: ToolContext, order: str = ORDER, items: tuple[str, ...] = (ITEM,)) -> RefundQuote:
    result = invoke_tool(
        ctx,
        "calculate_refund_quote",
        {"order_id": order, "item_ids": items, "reason_code": "DAMAGED"},
    )
    assert result.ok, result.policy_notice
    return RefundQuote.model_validate(result.facts)


def cash(q: RefundQuote) -> dict[str, object]:
    return {
        "order_id": q.order_id,
        "item_id": q.item_ids[0],
        "expected_order_version": q.order_version,
        "after_sales_type": "RETURN_REFUND",
        "reason_code": q.reason_code,
        "reason": "货损",
        "refund_cents": 100,
        "idempotency_key": "apply",
        "quote": q.model_dump(mode="json"),
    }


def test_catalog_and_public_input_contract(ctx: ToolContext) -> None:
    assert {d.name for d in list_tools(risk_level="read")} == READS
    assert {d.name for d in list_tools(risk_level="write")} == WRITES
    for tool in list_tools():
        schema = tool.args_schema.model_json_schema()
        assert schema["additionalProperties"] is False
        assert {"actor_user_id", "session", "now", "policy"}.isdisjoint(schema["properties"])
        if tool.risk_level == "write":
            assert "idempotency_key" in schema["required"]
    assert {d.name for d in select_tools(allowed_names=["cancel_order", "get_order_detail"])} == {
        "cancel_order",
        "get_order_detail",
    }
    assert not select_tools(allowed_names=[])
    limited = ToolCatalog(select_tools(allowed_names=["list_user_orders"]))
    assert limited.invoke_tool(ctx, "cancel_order", {}).error_code == ErrorCode.NOT_FOUND
    with pytest.raises(TypeError):
        select_tools(allowed_names="prefix_cancel_order_suffix")
    for name, args in [
        ("missing", {}),
        ("search_products", {"max_price_cents": 100.5}),
        ("list_user_orders", {"user_id": "buyer", "limit": True}),
        ("get_order_detail", {"order_id": ORDER, "actor_user_id": "member"}),
    ]:
        result = invoke_tool(ctx, name, args)
        assert not result.ok and result.error_code and result.policy_notice


def test_read_tools_return_facts_without_writes(ctx: ToolContext) -> None:
    before = export_db_snapshot(ctx.session, include_idempotency=True)

    def read(name: str, args: dict[str, object]) -> dict[str, object]:
        result = invoke_tool(ctx, name, args)
        assert result.ok and result.risk_level == "read", result.policy_notice
        assert result.model_dump_json()
        return result.facts

    products = read("search_products", {"category": "audio"})["products"]
    assert isinstance(products, list) and products[0]["product_id"] == "headset"
    stock = invoke_tool(ctx, "get_sku_stock_and_price", {"sku_id": "black"})
    assert stock.ok and stock.policy_notice and "缺货" in stock.policy_notice
    assert stock.facts["available_stock"] == 0
    alternatives = stock.facts["alternatives"]
    assert isinstance(alternatives, list) and alternatives[0]["sku_id"] == "white"
    orders = read("list_user_orders", {"user_id": "buyer"})["orders"]
    assert isinstance(orders, list) and {r["order_id"] for r in orders} == {
        ORDER,
        "awaiting-dispatch",
    }
    assert read("get_order_detail", {"order_id": ORDER})["user_id"] == "buyer"
    shipments = read("get_shipment_tracking", {"order_id": ORDER})["shipments"]
    assert isinstance(shipments, list) and shipments[0]["tracking_no"] == "recent-track"
    for action, args, expected in [
        ("CHANGE_ADDRESS", {}, "deny"),
        ("RETURN_REFUND", {"item_id": ITEM, "reason_code": "NO_REASON"}, "allow"),
        ("EXCHANGE", {"item_id": ITEM, "target_sku_id": "black", "reason_code": "DAMAGED"}, "deny"),
    ]:
        assert (
            read(
                "check_after_sales_eligibility", {"order_id": ORDER, "action_type": action, **args}
            )["decision"]
            == expected
        )
    assert quote(ctx).max_refundable_cents == 10000
    draft = invoke_tool(
        ctx,
        "prepare_checkout_draft",
        {"user_id": "buyer", "items": [{"sku_id": "white", "qty": 1}]},
    )
    assert draft.ok and draft.policy_notice and "扣款" in draft.policy_notice
    assert draft.facts["requires_user_checkout_confirmation"] is True
    shortage = invoke_tool(
        ctx,
        "prepare_checkout_draft",
        {"user_id": "buyer", "items": [{"sku_id": "black", "qty": 1}]},
    )
    assert shortage.error_code == ErrorCode.INSUFFICIENT_STOCK
    lines = shortage.facts["out_of_stock_items"]
    assert isinstance(lines, list) and lines[0]["alternatives"][0]["sku_id"] == "white"
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_confirmed_refund_replay_and_owner_gate(ctx: ToolContext) -> None:
    q = quote(ctx)
    args = cash(q)
    first = invoke_tool(ctx, "create_after_sales_request", args)
    receipt = MutationResult.model_validate(first.facts)
    saved = ctx.session.get(AfterSales, receipt.entity_id)
    assert first.ok and saved and saved.refund_cents == 100 and saved.status == "APPLIED"
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    later = replace(ctx, now=q.expires_at + timedelta(days=1))
    replay = invoke_tool(later, "create_after_sales_request", args)
    assert replay.ok and MutationResult.model_validate(replay.facts).replayed
    for changes in (
        {"refund_cents": 101},
        {"quote": {**q.model_dump(mode="json"), "quote_hash": "x"}},
    ):
        result = invoke_tool(later, "create_after_sales_request", {**args, **changes})
        assert result.error_code == ErrorCode.IDEMPOTENCY_CONFLICT
    foreign = replace(ctx, actor_user_id="member")
    for name, raw in [
        ("get_order_detail", {"order_id": ORDER}),
        ("get_shipment_tracking", {"order_id": ORDER}),
        ("list_user_orders", {"user_id": "buyer"}),
        ("create_after_sales_request", args),
        ("prepare_checkout_draft", {"user_id": "buyer", "items": [{"sku_id": "white", "qty": 1}]}),
        (
            "calculate_refund_quote",
            {"order_id": "older-delivery", "item_ids": [ITEM], "reason_code": "DAMAGED"},
        ),
    ]:
        blocked = invoke_tool(foreign, name, raw)
        assert not blocked.ok and blocked.error_code == ErrorCode.NOT_FOUND and not blocked.facts
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


@pytest.mark.parametrize(
    "case",
    [
        "over_amount",
        "over_freight",
        "expired",
        "stale",
        "foreign_item",
        "multi",
        "reason",
        "hash",
        "missing_quote",
        "window",
        "red_line",
    ],
)
def test_cash_recheck_leaves_no_case_or_receipt(ctx: ToolContext, case: str) -> None:
    if case == "red_line":
        ctx.session.execute(update(Order).where(Order.order_id == ORDER).values(paid_cents=30000))
        ctx.session.execute(
            update(OrderItem)
            .where(OrderItem.item_id == ITEM)
            .values(paid_cents=30000, unit_price_cents=30000)
        )
    if case == "window":
        ctx = replace(ctx, now=NOW + timedelta(days=16))
    q = quote(ctx)
    args = cash(q)
    if case == "multi":
        multi = quote(ctx, "awaiting-dispatch", ("paid-headset", "paid-pouches"))
        args = {**cash(multi), "after_sales_type": "REFUND_ONLY"}
    elif case == "foreign_item":
        other = quote(ctx, "awaiting-dispatch", ("paid-pouches",))
        args = {**cash(other), "item_id": "paid-headset", "after_sales_type": "REFUND_ONLY"}
    elif case == "over_amount":
        args["refund_cents"] = q.max_refundable_cents + 1
    elif case == "over_freight":
        args["shipping_refund_cents"] = 1
    elif case == "expired":
        ctx = replace(ctx, now=q.expires_at)
    elif case == "stale":
        ctx.session.execute(update(Order).where(Order.order_id == ORDER).values(version=2))
    elif case == "reason":
        args["reason_code"] = "QUALITY_DEFECT"
    elif case == "hash":
        args["quote"] = {**q.model_dump(mode="json"), "quote_hash": "altered"}
    elif case == "missing_quote":
        args.pop("quote")
    elif case == "red_line":
        args["refund_cents"] = 20001
    ctx.session.commit()
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = invoke_tool(ctx, "create_after_sales_request", args)
    assert not result.ok and result.policy_notice and result.error_code
    if case in {"window", "red_line"}:
        assert result.facts["decision"] == ("deny" if case == "window" else "require_human")
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


@pytest.mark.parametrize(
    "target,price,success",
    [
        (None, 10000, False),
        ("black", 10000, False),
        ("white", 10100, False),
        ("white", 10000, True),
    ],
)
def test_exchange_eligibility_before_write(
    ctx: ToolContext, target: str | None, price: int, success: bool
) -> None:
    ctx.session.execute(update(Sku).where(Sku.sku_id == "white").values(price_cents=price))
    ctx.session.commit()
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = invoke_tool(
        ctx,
        "create_after_sales_request",
        {
            "order_id": ORDER,
            "item_id": ITEM,
            "reason_code": "DAMAGED",
            "reason": "换新",
            "after_sales_type": "EXCHANGE",
            "expected_order_version": 1,
            "idempotency_key": "exchange",
            "target_sku_id": target,
            "refund_cents": 0,
        },
    )
    assert result.ok == success
    if success:
        saved = ctx.session.get(AfterSales, MutationResult.model_validate(result.facts).entity_id)
        assert saved and saved.target_sku_id == target and saved.refund_cents == 0
    else:
        assert export_db_snapshot(ctx.session, include_idempotency=True) == before


@pytest.mark.parametrize(
    "status,kind,goods,success",
    [
        ("PAID", "REFUND_ONLY", 9999, False),
        ("PAID", "REFUND_ONLY", 10000, True),
        ("DELIVERED", "REFUND_ONLY", 10000, True),
        ("DELIVERED", "RETURN_REFUND", 10000, True),
    ],
)
def test_freight_write_requires_qualifying_action(
    ctx: ToolContext, status: str, kind: str, goods: int, success: bool
) -> None:
    change = (
        update(Order)
        .where(Order.order_id == ORDER)
        .values(status=status, paid_cents=10600, shipping_cents=600)
    )
    if status == "PAID":
        change = change.values(shipped_at=None, delivered_at=None)
    ctx.session.execute(change)
    ctx.session.commit()
    q = quote(ctx)
    assert q.shipping_refund_cents == 600
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = invoke_tool(
        ctx,
        "create_after_sales_request",
        {**cash(q), "after_sales_type": kind, "refund_cents": goods, "shipping_refund_cents": 600},
    )
    assert result.ok == success
    if success:
        saved = ctx.session.get(AfterSales, MutationResult.model_validate(result.facts).entity_id)
        assert saved and (saved.refund_cents, saved.shipping_refund_cents) == (goods, 600)
    else:
        assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_service_receipt_cannot_replace_tool_confirmation(ctx: ToolContext) -> None:
    args = cash(quote(ctx))
    args.pop("quote")
    create_after_sales_request(
        ctx.session,
        idempotency_key="apply",
        order_id=ORDER,
        item_id=ITEM,
        expected_order_version=1,
        after_sales_type="RETURN_REFUND",
        refund_cents=100,
        reason="货损",
        reason_code="DAMAGED",
    )
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = invoke_tool(ctx, "create_after_sales_request", args)
    assert result.error_code == ErrorCode.IDEMPOTENCY_CONFLICT and not result.facts
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_address_cancel_and_ticket_use_authoritative_writes(ctx: ToolContext) -> None:
    address = {"expected_version": 1, "idempotency_key": "address", "new_address": "新地址"}
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    assert not invoke_tool(ctx, "update_shipping_address", {**address, "order_id": ORDER}).ok
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before
    oid = "awaiting-dispatch"
    forged = invoke_tool(
        replace(ctx, actor_user_id="member"),
        "update_shipping_address",
        {**address, "order_id": oid, "actor_user_id": "buyer"},
    )
    assert forged.error_code == ErrorCode.VALIDATION_ERROR and not forged.facts
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before
    assert invoke_tool(ctx, "update_shipping_address", {**address, "order_id": oid}).ok
    order = ctx.session.get(Order, oid)
    assert order and order.shipping_address == "新地址"
    cancel = invoke_tool(
        ctx,
        "cancel_order",
        {"order_id": oid, "expected_version": 2, "reason": "不需要了", "idempotency_key": "cancel"},
    )
    assert cancel.ok and order.status == "CANCELLED"
    args = {
        "order_id": ORDER,
        "user_id": "buyer",
        "category": "damage",
        "summary": "请复核",
        "evidence_refs": ["photo"],
        "idempotency_key": "ticket",
    }
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    assert not invoke_tool(
        replace(ctx, actor_user_id="member"), "escalate_to_human_ticket", args
    ).ok
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before
    ticket = invoke_tool(ctx, "escalate_to_human_ticket", args)
    saved = ctx.session.get(DisputeTicket, MutationResult.model_validate(ticket.facts).entity_id)
    assert ticket.ok and saved and saved.user_id == "buyer" and saved.evidence_refs == ["photo"]
