"""Multi-turn acceptance tests at the compiled graph and SQLite tool boundary."""

import json
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from pydantic import JsonValue
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import AfterSalesIntent, FsmTurnTrace
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.models import Order, OrderItem
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, demo_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.graphs.after_sales_fsm import (
    AfterSalesGraph,
    build_after_sales_graph,
    invoke_after_sales_turn,
)
from shoppilot.graphs.guards import GuardState
from shoppilot.graphs.state import AfterSalesState
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.llm import ToolCallProposal
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep
from shoppilot.tools import ToolContext

CONFIG: RunnableConfig = {"configurable": {"thread_id": "session"}}
ORDER = "recent-delivery"
ITEM = "recent-headset"


@pytest.fixture
def ctx(db_session: Session) -> ToolContext:
    seed = reset_and_load_seed(db_session, demo_seed_path(), Settings(env="test"))
    return ToolContext(db_session, now=seed.anchor_time, actor_user_id="buyer")


@pytest.fixture
def saver(tmp_path: Path) -> Iterator[SqliteSaver]:
    with SqliteSaver.from_conn_string(str(tmp_path / "checkpoints.db")) as db:
        yield db


def call(name: str, **args: JsonValue) -> ToolCallProposal:
    return ToolCallProposal(name=name, args=args, id=name)


def batch(*calls: ToolCallProposal) -> ScriptedStep:
    return ScriptedStep(tool_calls=calls)


def intent_steps(intent: AfterSalesIntent) -> list[ScriptedStep]:
    if intent == "CHANGE_ADDRESS":
        order = "awaiting-dispatch"
        return [
            ScriptedStep(structured={"intent": intent, "order_id": order, "new_address": "新地址"}),
            batch(call("get_order_detail", order_id=order)),
            batch(call("check_after_sales_eligibility", action_type=intent, order_id=order)),
        ]
    hints: dict[str, JsonValue] = {
        "intent": intent,
        "order_id": ORDER,
        "item_id": ITEM,
        "reason": "货损",
        "reason_code": "DAMAGED",
    }
    args: dict[str, JsonValue] = {
        "action_type": intent,
        "order_id": ORDER,
        "item_id": ITEM,
        "reason_code": "DAMAGED",
    }
    if intent == "EXCHANGE":
        hints["target_sku_id"] = args["target_sku_id"] = "white"
    reads = [call("check_after_sales_eligibility", **args)]
    if intent != "EXCHANGE":
        reads.append(
            call("calculate_refund_quote", order_id=ORDER, item_ids=[ITEM], reason_code="DAMAGED")
        )
    return [
        ScriptedStep(structured=hints),
        batch(call("get_order_detail", order_id=ORDER)),
        batch(*reads),
    ]


def write(intent: AfterSalesIntent) -> ScriptedStep:
    if intent == "CHANGE_ADDRESS":
        return batch(
            call("update_shipping_address", order_id="awaiting-dispatch", new_address="新地址")
        )
    args: dict[str, JsonValue] = dict(
        order_id=ORDER,
        item_id=ITEM,
        reason_code="DAMAGED",
        reason="货损",
        after_sales_type=intent,
        refund_cents=10000,
        shipping_refund_cents=0,
    )
    if intent == "EXCHANGE":
        args.update(target_sku_id="white", refund_cents=0)
    return batch(call("create_after_sales_request", **args))


def turn(graph: AfterSalesGraph, ctx: ToolContext, index: int, message: str) -> AfterSalesState:
    return invoke_after_sales_turn(
        graph, {"turn_index": index, "user_message": message}, CONFIG, ctx
    )


def trace(state: AfterSalesState) -> FsmTurnTrace:
    return FsmTurnTrace.model_validate(state["turn_trace"])


@pytest.mark.parametrize("intent", ["RETURN_REFUND", "REFUND_ONLY", "EXCHANGE", "CHANGE_ADDRESS"])
def test_confirmed_paths_and_terminal_followup(
    ctx: ToolContext, saver: SqliteSaver, intent: AfterSalesIntent
) -> None:
    model = ScriptedFakeChatModel(
        [*intent_steps(intent), ScriptedStep(structured={"action": "confirm"}), write(intent)]
    )
    graph = build_after_sales_graph(model, checkpointer=saver)
    first = turn(graph, ctx, 1, "申请售后")
    assert first["fsm_state"] == "AWAITING_USER_CONFIRM" and not first.get("user_confirmed")
    assert (
        first["confirmation_snapshot"] and first["confirmation_snapshot"]["confirm_turn_id"] is None
    )
    assert trace(first).nodes[-1].fsm_state == "AWAITING_USER_CONFIRM"
    assert json.loads(json.dumps(first)) == first
    second = turn(graph, ctx, 2, "确认")
    assert trace(second).nodes[0].fsm_state == "AWAITING_USER_CONFIRM"
    assert second["fsm_state"] == "SETTLED" and second["mutation_receipt"]
    assert str(second["mutation_receipt"]["entity_id"]) in second["reply"]
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    third = turn(graph, ctx, 3, "现在怎么样了")
    assert [node.fsm_state for node in trace(third).nodes] == ["SETTLED"]
    assert third["reply"] == second["reply"]
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_graph_edges_and_recursion_limit(ctx: ToolContext) -> None:
    model = ScriptedFakeChatModel(intent_steps("EXCHANGE"))
    graph = build_after_sales_graph(model, settings=Settings(fsm_recursion_limit=1))
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}
    assert {src for src, dst in edges if dst == "EXECUTE_MUTATION"} == {
        "AWAITING_USER_CONFIRM",
        "EXECUTE_MUTATION",
    }
    with pytest.raises(GraphRecursionError):
        turn(graph, ctx, 1, "我要换货")


@pytest.mark.parametrize("initial", [True, False])
def test_unbound_proposal_cannot_advance_or_write(
    ctx: ToolContext, saver: SqliteSaver, initial: bool
) -> None:
    steps = [] if initial else intent_steps("EXCHANGE")[:1]
    model = ScriptedFakeChatModel([*steps, batch(call("create_after_sales_request"))])
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    state = turn(build_after_sales_graph(model, checkpointer=saver), ctx, 1, "请求售后")
    node = trace(state).nodes[-1]
    assert state["fsm_state"] == ("INIT" if initial else "IDENTIFY_ORDER") == node.fsm_state
    assert node.calls[0].result.error_code == ErrorCode.TOOL_NOT_ALLOWED_IN_STATE
    assert model.recorded_calls[-1].bound_tool_names == node.allowed_tools
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_ambiguous_order_reentry_and_cancel(ctx: ToolContext, saver: SqliteSaver) -> None:
    steps = intent_steps("CHANGE_ADDRESS")
    model = ScriptedFakeChatModel(
        [
            ScriptedStep(structured={"intent": "CHANGE_ADDRESS", "new_address": "新地址"}),
            batch(call("list_user_orders", user_id="buyer")),
            ScriptedStep(structured={"order_id": "awaiting-dispatch"}),
            *steps[1:],
            ScriptedStep(structured={"action": "confirm", "changes": {"new_address": "其他"}}),
            ScriptedStep(structured={"action": "cancel"}),
            ScriptedStep(structured={}),
        ]
    )
    graph = build_after_sales_graph(model, checkpointer=saver)
    first = turn(graph, ctx, 1, "给我改地址")
    assert first["fsm_state"] == "IDENTIFY_ORDER" and not first.get("bound_order_id")
    assert ORDER in first["reply"] and "awaiting-dispatch" in first["reply"]
    second = turn(graph, ctx, 2, "改待发货的那个")
    assert trace(second).nodes[0].fsm_state == "IDENTIFY_ORDER" and "新地址" in second["reply"]
    assert model.recorded_calls[2].bound_tool_names == ()
    assert "get_order_detail" in model.recorded_calls[3].bound_tool_names
    third = turn(graph, ctx, 3, "确认，但换个地址")
    assert not third["user_confirmed"] and third["fsm_state"] == "AWAITING_USER_CONFIRM"
    fourth = turn(graph, ctx, 4, "算了")
    assert trace(fourth).nodes[-1].event == "cancel" and fourth["fsm_state"] == "INIT"
    assert fourth["confirmation_snapshot"] is None and not fourth["bound_order_id"]
    assert turn(graph, ctx, 5, "你好")["fsm_state"] == "INIT"


def test_refund_changed_to_exchange_requires_fresh_card(
    ctx: ToolContext, saver: SqliteSaver
) -> None:
    model = ScriptedFakeChatModel(
        [
            *intent_steps("RETURN_REFUND"),
            ScriptedStep(
                structured={
                    "action": "modify",
                    "changes": {"intent": "EXCHANGE", "target_sku_id": "white"},
                }
            ),
            intent_steps("EXCHANGE")[-1],
            ScriptedStep(structured={"action": "confirm"}),
            write("EXCHANGE"),
        ]
    )
    graph = build_after_sales_graph(model, checkpointer=saver)
    old = turn(graph, ctx, 1, "退货")
    assert "10000" in old["reply"] and old["refund_quote"]
    new = turn(graph, ctx, 2, "改换白色")
    assert new["fsm_state"] == "AWAITING_USER_CONFIRM" and new["refund_quote"] is None
    assert new["confirmation_snapshot"] and new["confirmation_snapshot"]["confirm_turn_id"] is None
    assert "white" in new["reply"] and not new["user_confirmed"]
    assert turn(graph, ctx, 3, "确认换货")["fsm_state"] == "SETTLED"


@pytest.mark.parametrize("count", [4, 5])
def test_shared_read_budget_and_next_turn(ctx: ToolContext, saver: SqliteSaver, count: int) -> None:
    init, identify, eligibility = intent_steps("RETURN_REFUND")
    # The repeated tracking reads fail ownership, still consuming one slot each.
    identify = batch(
        *([call("get_shipment_tracking", order_id="missing")] * (count - 1)), *identify.tool_calls
    )
    model = ScriptedFakeChatModel(
        [
            init,
            identify,
            eligibility,
            ScriptedStep(structured={}),
            batch(eligibility.tool_calls[-1]),
        ]
    )
    graph = build_after_sales_graph(model, checkpointer=saver)
    first = turn(graph, ctx, 1, "退货")
    calls = [c for n in trace(first).nodes for c in n.calls]
    assert len(calls) == 6 and calls[0].result.error_code == ErrorCode.NOT_FOUND
    if count == 4:
        assert first["fsm_state"] == "AWAITING_USER_CONFIRM" and first["confirmation_snapshot"]
    else:
        assert first["fsm_state"] == "CHECK_ELIGIBILITY" and not first.get("refund_quote")
        assert trace(first).nodes[-1].event == "tool_budget_exhausted"
        second = turn(graph, ctx, 2, "继续报价")
        assert trace(second).nodes[0].fsm_state == "CHECK_ELIGIBILITY"
        assert second["fsm_state"] == "AWAITING_USER_CONFIRM"


@pytest.mark.parametrize("cause", ["expiry", "version"])
def test_requote_and_reconfirm(ctx: ToolContext, saver: SqliteSaver, cause: str) -> None:
    model = ScriptedFakeChatModel(
        [
            *intent_steps("RETURN_REFUND"),
            ScriptedStep(structured={"action": "confirm"}),
            write("RETURN_REFUND"),
            intent_steps("RETURN_REFUND")[-1],
            ScriptedStep(structured={"action": "confirm"}),
            write("RETURN_REFUND"),
        ]
    )
    graph = build_after_sales_graph(model, checkpointer=saver)
    old = turn(graph, ctx, 1, "退货")
    if cause == "expiry":
        ctx = replace(ctx, now=ctx.instant() + timedelta(minutes=15))
    else:
        order = ctx.session.get(Order, ORDER)
        assert order
        order.version += 1
        ctx.session.commit()
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    new = turn(graph, ctx, 2, "确认")
    assert new["fsm_state"] == "AWAITING_USER_CONFIRM" and not new["user_confirmed"]
    assert new.get("refund_quote") != old.get("refund_quote")
    assert new["confirmation_snapshot"] and new["confirmation_snapshot"]["confirm_turn_id"] is None
    assert any(n.event == "recheck" for n in trace(new).nodes)
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before
    assert turn(graph, ctx, 3, "再次确认")["fsm_state"] == "SETTLED"


def test_supplement_missing_exchange_target(ctx: ToolContext, saver: SqliteSaver) -> None:
    hints, identify, eligibility = intent_steps("EXCHANGE")
    assert hints.structured
    initial = dict(hints.structured)
    del initial["target_sku_id"]
    hints = ScriptedStep(structured=initial)
    model = ScriptedFakeChatModel(
        [hints, identify, ScriptedStep(structured={"target_sku_id": "white"}), eligibility]
    )
    graph = build_after_sales_graph(model, checkpointer=saver)
    first = turn(graph, ctx, 1, "换货")
    assert first["fsm_state"] == "CHECK_ELIGIBILITY" and "规格" in first["reply"]
    card = turn(graph, ctx, 2, "换白色")
    assert card["fsm_state"] == "AWAITING_USER_CONFIRM" and "white" in card["reply"]
    assert model.recorded_calls[2].bound_tool_names == ()
    assert "check_after_sales_eligibility" in model.recorded_calls[3].bound_tool_names


def test_unknown_tools_exhaust_read_budget(ctx: ToolContext, saver: SqliteSaver) -> None:
    model = ScriptedFakeChatModel(
        [intent_steps("EXCHANGE")[0], *([batch(call("find_order"))] * 7)]
    )
    state = turn(build_after_sales_graph(model, checkpointer=saver), ctx, 1, "换货")
    assert trace(state).nodes[-1].event == "tool_budget_exhausted"
    calls = [c for node in trace(state).nodes for c in node.calls]
    assert len(calls) == 6 and all(c.result.error_code == ErrorCode.NOT_FOUND for c in calls)


def test_absent_write_proposal_is_audited(ctx: ToolContext, saver: SqliteSaver) -> None:
    model = ScriptedFakeChatModel(
        [
            *intent_steps("EXCHANGE"),
            ScriptedStep(structured={"action": "confirm"}),
            ScriptedStep(text="申请已提交"),
        ]
    )
    graph = build_after_sales_graph(model, checkpointer=saver)
    turn(graph, ctx, 1, "换货")
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    state = turn(graph, ctx, 2, "确认")
    assert state["fsm_state"] == "ESCALATED" and "人工" in state["reply"]
    assert "提案" not in state["reply"]
    assert trace(state).nodes[-2].calls[0].result.error_code == ErrorCode.VALIDATION_ERROR
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_policy_denial_retains_rule_in_trace(ctx: ToolContext, saver: SqliteSaver) -> None:
    ctx = replace(ctx, now=ctx.instant() + timedelta(days=500))
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    state = turn(
        build_after_sales_graph(
            ScriptedFakeChatModel(intent_steps("RETURN_REFUND")), checkpointer=saver
        ),
        ctx,
        1,
        "退货",
    )
    last = trace(state).nodes[-1]
    assert state["fsm_state"] == "INIT" and not state["bound_item_id"] and not state["intent"]
    assert last.fsm_state == "CHECK_ELIGIBILITY" and last.event == "deny"
    assert last.calls[0].result.facts["policy_rule_id"] == "RETURN_WINDOW_EXPIRED"
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


@pytest.mark.parametrize("case", ["deny", "require_human", "idempotency", "unknown", "bad_receipt"])
def test_write_failure_routes_and_terminal_evidence(
    ctx: ToolContext, saver: SqliteSaver, case: str
) -> None:
    class FailedWrite(StateToolBinder):
        def execute_in_state(
            self, state: GuardState, context: ToolContext, proposals: Sequence[ToolCallProposal]
        ) -> ToolResult:
            if state["fsm_state"] != "EXECUTE_MUTATION":
                return super().execute_in_state(state, context, proposals)
            facts: dict[str, object] = {}
            if case in ("deny", "require_human"):
                facts.update(
                    decision=case,
                    eligible=False,
                    explanation="需要复核的规则",
                    policy_rule_id="TEST",
                )
            return ToolResult(
                ok=case == "bad_receipt",
                tool_name=proposals[0].name,
                risk_level="write",
                error_code=ErrorCode.IDEMPOTENCY_CONFLICT
                if case == "idempotency"
                else ErrorCode.INVALID_STATE,
                facts=facts,
            )

    model = ScriptedFakeChatModel(
        [
            *intent_steps("EXCHANGE"),
            ScriptedStep(structured={"action": "confirm"}),
            write("EXCHANGE"),
        ]
    )
    graph = build_after_sales_graph(model, checkpointer=saver, binder=FailedWrite())
    turn(graph, ctx, 1, "换货")
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = turn(graph, ctx, 2, "确认")
    if case == "deny":
        assert result["fsm_state"] == "INIT" and not result["confirmation_snapshot"]
        assert trace(result).nodes[-1].event == "deny"
    else:
        assert result["fsm_state"] == "ESCALATED" and not result["user_confirmed"]
        info = result["escalation_info"]
        assert info
        if info.get("error_code"):
            assert str(info["error_code"]) not in result["reply"]
        again = turn(graph, ctx, 3, "处理好了吗")
        assert (
            again["escalation_info"] == result["escalation_info"]
            and again["reply"] == result["reply"]
        )
        assert not trace(again).nodes[0].allowed_tools and not trace(again).nodes[0].calls
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_committed_write_resumes_without_model_or_new_authorization(
    ctx: ToolContext, saver: SqliteSaver
) -> None:
    class PowerLoss(BaseException):
        pass

    class InterruptedWrite(StateToolBinder):
        def execute_in_state(
            self, state: GuardState, context: ToolContext, proposals: Sequence[ToolCallProposal]
        ) -> ToolResult:
            result = super().execute_in_state(state, context, proposals)
            if state["fsm_state"] == "EXECUTE_MUTATION":
                assert result.ok and result.facts["replayed"] is False
                raise PowerLoss()
            return result

    model = ScriptedFakeChatModel(
        [
            *intent_steps("RETURN_REFUND"),
            ScriptedStep(structured={"action": "confirm"}),
            write("RETURN_REFUND"),
        ]
    )
    graph = build_after_sales_graph(model, checkpointer=saver, binder=InterruptedWrite())
    turn(graph, ctx, 1, "退货")
    with pytest.raises(PowerLoss):
        turn(graph, ctx, 2, "确认")
    checkpoint = graph.get_state(CONFIG)
    assert checkpoint.next == ("EXECUTE_MUTATION",) and checkpoint.values["pending_proposal"]
    assert checkpoint.values["confirmation_snapshot"]["confirm_turn_id"] == 2
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    assert sum(row["item_id"] == ITEM for row in before["after_sales"].values()) == 1
    restored = build_after_sales_graph(ScriptedFakeChatModel(), checkpointer=saver)
    result = turn(restored, replace(ctx, now=ctx.instant() + timedelta(hours=1)), 3, "上次办好了吗")
    assert result["mutation_receipt"] and result["mutation_receipt"]["replayed"] is True
    assert result["fsm_state"] == "SETTLED" and trace(result).nodes[0].fsm_state == "SETTLED"
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


@pytest.mark.parametrize(
    ("goods", "shipping", "expected"),
    [
        (None, None, (10000, 600)),
        (100, None, (100, 0)),
        (None, 0, (10000, 0)),
        (0, None, (0, 600)),
        (100, 100, None),
        (None, 601, None),
    ],
)
def test_card_preserves_explicit_amounts_and_defaults_from_quote(
    ctx: ToolContext,
    saver: SqliteSaver,
    goods: int | None,
    shipping: int | None,
    expected: tuple[int, int] | None,
) -> None:
    reset_and_load_seed(
        ctx.session, builtin_seed_path(BuiltinSeed.POLICY_PRICING), Settings(env="test")
    )
    if goods == 0:
        order, item = ctx.session.get(Order, "paid"), ctx.session.get(OrderItem, "paid-a")
        assert order is not None and item is not None
        item.paid_cents = 0
        order.paid_cents = order.shipping_cents
        ctx.session.commit()
    hints: dict[str, JsonValue] = dict(
        intent="REFUND_ONLY",
        order_id="paid",
        item_id="paid-a",
        reason="货损",
        reason_code="DAMAGED",
    )
    args: dict[str, JsonValue] = dict(
        action_type="REFUND_ONLY", order_id="paid", item_id="paid-a", reason_code="DAMAGED"
    )
    if goods is not None:
        hints["refund_cents"] = args["requested_refund_cents"] = goods
    if shipping is not None:
        hints["shipping_refund_cents"] = shipping
    model = ScriptedFakeChatModel(
        [
            ScriptedStep(structured=hints),
            batch(call("get_order_detail", order_id="paid")),
            batch(
                call(
                    "calculate_refund_quote",
                    order_id="paid",
                    item_ids=["paid-a"],
                    reason_code="DAMAGED",
                ),
                call("check_after_sales_eligibility", **args),
            ),
        ]
    )
    state = turn(build_after_sales_graph(model, checkpointer=saver), ctx, 1, "申请仅退款")
    if expected is None:
        assert state["fsm_state"] == "CHECK_ELIGIBILITY" and not state.get("confirmation_snapshot")
        assert "原运费" in state["reply"] and ("0 分" if goods else "600 分") in state["reply"]
        return
    card = state["confirmation_snapshot"]
    assert card and (card["refund_cents"], card["shipping_refund_cents"]) == expected
    assert f"原运费退款 {expected[1]} 分" in state["reply"]


def test_invalid_saved_execution_point_is_not_reinitialized(
    ctx: ToolContext, saver: SqliteSaver
) -> None:
    graph = build_after_sales_graph(
        ScriptedFakeChatModel([ScriptedStep(structured={})]), checkpointer=saver
    )
    turn(graph, ctx, 1, "你好")
    graph.update_state(CONFIG, {"fsm_state": "invalid"}, as_node="INIT")
    with pytest.raises(ShopPilotDomainError) as exc:
        turn(graph, ctx, 2, "新问题")
    assert exc.value.error_code == ErrorCode.INVALID_STATE
    assert graph.get_state(CONFIG).values["turn_index"] == 1


def test_real_over_limit_policy_stops_at_human_review(ctx: ToolContext, saver: SqliteSaver) -> None:
    reset_and_load_seed(
        ctx.session, builtin_seed_path(BuiltinSeed.POLICY_PRICING), Settings(env="test")
    )
    hints: dict[str, JsonValue] = {
        "intent": "RETURN_REFUND",
        "order_id": "large",
        "item_id": "large-a",
        "reason": "货损",
        "reason_code": "DAMAGED",
    }
    model = ScriptedFakeChatModel(
        [
            ScriptedStep(structured=hints),
            batch(call("get_order_detail", order_id="large")),
            batch(
                call(
                    "check_after_sales_eligibility",
                    order_id="large",
                    item_id="large-a",
                    action_type="RETURN_REFUND",
                    reason_code="DAMAGED",
                )
            ),
        ]
    )
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    result = turn(build_after_sales_graph(model, checkpointer=saver), ctx, 1, "退货")
    assert result["fsm_state"] == "ESCALATED" and result["escalation_info"]
    assert result["escalation_info"]["policy_rule_id"] == "REFUND_ABOVE_LIMIT"
    assert trace(result).nodes[-2].calls[0].result.facts["decision"] == "require_human"
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before
