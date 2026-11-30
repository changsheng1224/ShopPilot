"""Contracts between model tool proposals, checkpoint guards and the commerce registry."""

from dataclasses import replace
from datetime import timedelta
from itertools import product
from typing import get_args

import pytest
from pydantic import JsonValue
from sqlalchemy import event
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.fsm import AfterSalesIntent, ConfirmationChanges, FsmState
from shoppilot.db.models import AfterSales, Order
from shoppilot.db.seeder import demo_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.graphs.guards import (
    GuardState,
    build_idempotency_key,
    can_enter_awaiting_confirm,
    can_enter_check_eligibility,
    can_enter_execute_mutation,
    prepare_confirmation_snapshot,
    reset_stale_confirmation_state,
)
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.llm import ToolCallProposal
from shoppilot.tools import ToolContext, list_tools

BINDER = StateToolBinder()
ADDRESS = "update_shipping_address"
CLAIM = "create_after_sales_request"


@pytest.fixture
def ctx(db_session: Session) -> ToolContext:
    seed = reset_and_load_seed(db_session, demo_seed_path(), Settings(env="test"))
    return ToolContext(db_session, now=seed.anchor_time, actor_user_id="buyer")


def proposal(name: str, args: dict[str, JsonValue]) -> ToolCallProposal:
    return ToolCallProposal(name=name, args=args, id="proposal")


def test_visible_schema_for_every_state_and_intent() -> None:
    registered = {tool.name: tool for tool in list_tools()}
    for node, intent in product(get_args(FsmState.__value__), get_args(AfterSalesIntent.__value__)):
        names = BINDER.allowed_tool_names(node, intent)
        specs = BINDER.export_bound_tool_specs(node, intent)
        assert tuple(spec.name for spec in specs) == names
        if node == "EXECUTE_MUTATION":
            assert names == ((ADDRESS,) if intent == "CHANGE_ADDRESS" else (CLAIM,))
            fields = (
                {"order_id", "new_address"}
                if intent == "CHANGE_ADDRESS"
                else {
                    "order_id",
                    "item_id",
                    "reason_code",
                    "reason",
                    "after_sales_type",
                    "refund_cents",
                    "shipping_refund_cents",
                }
            )
            if intent == "EXCHANGE":
                fields.add("target_sku_id")
            schema = specs[0].parameters
            assert schema["additionalProperties"] is False
            properties, required = schema["properties"], schema["required"]
            assert isinstance(properties, dict) and isinstance(required, list)
            assert set(properties) == set(required) == fields
        else:
            expected = {
                "IDENTIFY_ORDER": ("list_user_orders", "get_order_detail", "get_shipment_tracking"),
                "CHECK_ELIGIBILITY": (
                    "check_after_sales_eligibility",
                    "calculate_refund_quote",
                    "get_sku_stock_and_price",
                ),
            }
            assert names == expected.get(node, ())
            for spec in specs:
                assert registered[spec.name].risk_level == "read"
                assert spec.parameters == registered[spec.name].args_schema.model_json_schema()
    assert BINDER.export_bound_tool_specs("EXECUTE_MUTATION") == ()


def test_registry_state_and_actor_checks_precede_dispatch(ctx: ToolContext) -> None:
    before = export_db_snapshot(ctx.session, include_idempotency=True)

    def reject_sql(*args: object) -> None:
        pytest.fail("Blocked tool dispatch issued SQL.")

    bind = ctx.session.get_bind()
    event.listen(bind, "before_cursor_execute", reject_sql)
    try:
        for node, name in product(get_args(FsmState.__value__), (ADDRESS, CLAIM, "cancel_order")):
            if node == "EXECUTE_MUTATION":
                continue
            result = BINDER.execute_in_state(
                {"fsm_state": node, "user_id": "buyer"}, ctx, [proposal(name, {})]
            )
            assert not result.ok and result.error_code == ErrorCode.TOOL_NOT_ALLOWED_IN_STATE
        state: GuardState = {"fsm_state": "IDENTIFY_ORDER", "user_id": "buyer"}
        unknown = BINDER.execute_in_state(state, ctx, [proposal("unknown", {})])
        assert unknown.error_code == ErrorCode.NOT_FOUND
        read = proposal("get_order_detail", {"order_id": "recent-delivery"})
        for actor in (None, " ", "member"):
            denied = BINDER.execute_in_state(state, replace(ctx, actor_user_id=actor), [read])
            assert not denied.ok and not denied.facts
    finally:
        event.remove(bind, "before_cursor_execute", reject_sql)
    assert BINDER.execute_in_state(state, ctx, [read]).facts["user_id"] == "buyer"
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def confirmed(ctx: ToolContext, intent: AfterSalesIntent) -> tuple[GuardState, ToolCallProposal]:
    addr = intent == "CHANGE_ADDRESS"
    order = "awaiting-dispatch" if addr else "recent-delivery"
    item = "recent-headset"
    state: GuardState = {
        "session_id": "session",
        "user_id": "buyer",
        "fsm_state": "IDENTIFY_ORDER",
        "intent": intent,
        "turn_index": 2,
    }

    def read(name: str, args: dict[str, JsonValue]) -> dict[str, object]:
        result = BINDER.execute_in_state(state, ctx, [proposal(name, args)])
        assert result.ok, result.policy_notice
        return result.facts

    assert not can_enter_check_eligibility(state)
    detail = read("get_order_detail", {"order_id": order})
    assert detail["order_id"] == order and detail["version"] == 1
    state.update(GuardState(bound_order_id=order, bound_order_version=1))
    args: dict[str, JsonValue] = {"order_id": order}
    eligibility: dict[str, JsonValue] = {"order_id": order, "action_type": intent}
    if addr:
        args["new_address"] = "新地址"
        state["new_address"] = "新地址"
    else:
        assert not can_enter_check_eligibility(state)
        state.update(GuardState(bound_item_id=item, reason="货损", reason_code="DAMAGED"))
        args.update(
            item_id=item,
            reason="货损",
            reason_code="DAMAGED",
            after_sales_type=intent,
            refund_cents=0,
            shipping_refund_cents=0,
        )
        eligibility.update(item_id=item, reason_code="DAMAGED")
    assert can_enter_check_eligibility(state)
    state["fsm_state"] = "CHECK_ELIGIBILITY"
    if intent == "EXCHANGE":
        args["target_sku_id"] = eligibility["target_sku_id"] = "white"
        state["target_sku_id"] = "white"
    elif not addr:
        state["refund_quote"] = read(
            "calculate_refund_quote",
            {"order_id": order, "item_ids": [item], "reason_code": "DAMAGED"},
        )
        eligibility["requested_refund_cents"] = args["refund_cents"] = 100
        state.update(GuardState(refund_cents=100, shipping_refund_cents=0))
    assert not can_enter_awaiting_confirm(state)
    state["eligibility_result"] = read("check_after_sales_eligibility", eligibility)
    assert can_enter_awaiting_confirm(state)
    card = prepare_confirmation_snapshot(state)
    assert card is not None and card.confirm_turn_id is None
    state.update(
        GuardState(
            confirmation_snapshot=card.model_copy(update={"confirm_turn_id": 2}).model_dump(
                mode="json"
            ),
            user_confirmed=True,
            fsm_state="EXECUTE_MUTATION",
        )
    )
    return state, proposal(ADDRESS if addr else CLAIM, args)


@pytest.mark.parametrize("intent", get_args(AfterSalesIntent.__value__))
def test_confirmed_writes_replay_through_real_tools(
    ctx: ToolContext, intent: AfterSalesIntent
) -> None:
    state, call = confirmed(ctx, intent)
    assert can_enter_execute_mutation(state, call.args)
    result = BINDER.execute_in_state(state, ctx, [call])
    assert result.ok, result.policy_notice
    receipt = MutationResult.model_validate(result.facts)
    order_id = state["bound_order_id"]
    assert order_id is not None
    key = build_idempotency_key("session", order_id, state.get("bound_item_id"), intent, 2)
    assert not receipt.replayed and receipt.idempotency_key == key
    if intent == "CHANGE_ADDRESS":
        order = ctx.session.get(Order, order_id)
        assert order is not None and order.shipping_address == call.args["new_address"]
    else:
        claim = ctx.session.get(AfterSales, receipt.entity_id)
        assert claim is not None and claim.after_sales_type == intent
        assert (claim.item_id, claim.reason, claim.reason_code) == (
            call.args["item_id"],
            call.args["reason"],
            call.args["reason_code"],
        )
        assert (claim.refund_cents, claim.shipping_refund_cents, claim.target_sku_id) == (
            call.args["refund_cents"],
            call.args["shipping_refund_cents"],
            call.args.get("target_sku_id"),
        )
    assert key != build_idempotency_key("session", order_id, state.get("bound_item_id"), intent, 3)
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    replay = BINDER.execute_in_state(
        state, replace(ctx, now=ctx.instant() + timedelta(days=1)), [call]
    )
    assert replay.ok and MutationResult.model_validate(replay.facts).replayed
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_rejected_changes_leave_no_business_or_idempotency_records(ctx: ToolContext) -> None:
    state, call = confirmed(ctx, "RETURN_REFUND")
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    bad_args: list[dict[str, JsonValue]] = [
        {**call.args, key: value}
        for key, value in (
            ("refund_cents", 101),
            ("item_id", "other"),
            ("refund_cents", False),
            ("quote", {}),
            ("quote_hash", "x"),
            ("expected_order_version", 1),
            ("idempotency_key", "changed"),
            ("shipping_refund_cents", "0"),
        )
    ]
    bad_args.append({k: v for k, v in call.args.items() if k != "shipping_refund_cents"})
    for args in bad_args:
        assert not can_enter_execute_mutation(state, args)
        assert not BINDER.execute_in_state(state, ctx, [proposal(CLAIM, args)]).ok
    for batch in ([], [call, call], [proposal(ADDRESS, call.args)]):
        assert not BINDER.execute_in_state(state, ctx, batch).ok
    quote = state["refund_quote"]
    assert quote
    for change in (
        GuardState(user_confirmed=False),
        GuardState(confirmation_snapshot=None),
        GuardState(refund_quote={**quote, "quote_hash": "b" * 64}),
        GuardState(refund_quote={**quote, "max_refundable_cents": 10001}),
        GuardState(bound_order_version=2),
        GuardState(refund_cents=101),
        GuardState(eligibility_result=None),
    ):
        changed: GuardState = {**state, **change}
        assert not BINDER.execute_in_state(changed, ctx, [call]).ok
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_change_of_mind_invalidates_prior_authorization(ctx: ToolContext) -> None:
    state, _ = confirmed(ctx, "RETURN_REFUND")
    changed = reset_stale_confirmation_state(
        state, changes=ConfirmationChanges(intent="EXCHANGE", target_sku_id="white")
    )
    assert changed["fsm_state"] == "CHECK_ELIGIBILITY" and changed["target_sku_id"] == "white"
    assert changed["intent"] == "EXCHANGE" and changed.get("refund_cents") in (None, 0)
    assert not changed["user_confirmed"] and changed["confirmation_snapshot"] is None
    assert changed["eligibility_result"] is None and changed["refund_quote"] is None
    changed = reset_stale_confirmation_state(state, changes=ConfirmationChanges(item_id="other"))
    assert changed["fsm_state"] == "IDENTIFY_ORDER" and changed["bound_item_id"] is None
    assert changed["item_hint"] == "other" and "bound_order_id" not in changed


@pytest.mark.parametrize("intent", ["RETURN_REFUND", "EXCHANGE", "CHANGE_ADDRESS"])
def test_card_requires_eligibility_for_current_claim(
    ctx: ToolContext, intent: AfterSalesIntent
) -> None:
    state, _ = confirmed(ctx, intent)
    eligibility = state["eligibility_result"]
    assert eligibility is not None
    facts = eligibility["facts"]
    assert isinstance(facts, dict)
    for decision in ("deny", "require_human"):
        state["eligibility_result"] = {**eligibility, "decision": decision}
        assert not can_enter_awaiting_confirm(state)
    mismatches: list[dict[str, object]] = [{"order_version": 2}, {"order_id": "another"}]
    if intent == "EXCHANGE":
        mismatches.extend(
            [
                {"target_price_cents": 999},
                {"required_qty": 13},
                {"target_sku_id": "black"},
                {"target_product_id": "another"},
            ]
        )
    elif intent == "RETURN_REFUND":
        mismatches.extend(
            [
                {"after_sales_type": "EXCHANGE"},
                {"refund_cents": 99},
                {"item_id": "another"},
                {"reason_code": "OTHER"},
            ]
        )
    else:
        state["new_address"] = " "
        state["eligibility_result"] = eligibility
        assert not can_enter_awaiting_confirm(state)
        state["new_address"] = "新地址"
    for drift in mismatches:
        state["eligibility_result"] = {**eligibility, "facts": {**facts, **drift}}
        assert not can_enter_awaiting_confirm(state)


def test_address_change_needs_new_confirmation_and_key(ctx: ToolContext) -> None:
    state, original = confirmed(ctx, "CHANGE_ADDRESS")
    state.update(
        reset_stale_confirmation_state(state, changes=ConfirmationChanges(new_address="乙地址"))
    )
    assert state["fsm_state"] == "CHECK_ELIGIBILITY" and not can_enter_execute_mutation(
        state, original.args
    )
    eligibility = BINDER.execute_in_state(
        state,
        ctx,
        [
            proposal(
                "check_after_sales_eligibility",
                {"order_id": "awaiting-dispatch", "action_type": "CHANGE_ADDRESS"},
            )
        ],
    )
    assert eligibility.ok
    state["eligibility_result"] = eligibility.facts
    card = prepare_confirmation_snapshot(state)
    assert card is not None and card.new_address == "乙地址" and card.confirm_turn_id is None
    state.update(
        GuardState(
            turn_index=4,
            user_confirmed=True,
            fsm_state="EXECUTE_MUTATION",
            confirmation_snapshot=card.model_copy(update={"confirm_turn_id": 4}).model_dump(
                mode="json"
            ),
        )
    )
    assert not BINDER.execute_in_state(state, ctx, [original]).ok
    revised = proposal(ADDRESS, {"order_id": card.order_id, "new_address": "乙地址"})
    receipt = BINDER.execute_in_state(state, ctx, [revised])
    assert receipt.ok and receipt.facts["idempotency_key"] == build_idempotency_key(
        "session", card.order_id, None, "CHANGE_ADDRESS", 4
    )
    assert receipt.facts["idempotency_key"] != build_idempotency_key(
        "session", card.order_id, None, "CHANGE_ADDRESS", 2
    )
