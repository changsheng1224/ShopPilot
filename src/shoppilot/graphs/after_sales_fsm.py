"""Compile the seven-node FSM with separate public turn inputs and private checkpoint state."""

from copy import copy
from typing import cast

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import get_runtime
from langgraph.types import Checkpointer, StateSnapshot

from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import FsmState
from shoppilot.contracts.guardrail import InjectionRisk, OutputFactContext
from shoppilot.graphs.nodes import run_node
from shoppilot.graphs.state import AfterSalesState, TurnInput, Visit
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.guardrails.output_guard import ModelComplianceReviewer, OutputComplianceGuard
from shoppilot.guardrails.tool_guard import ToolGuardrailMiddleware
from shoppilot.llm import ChatModelProtocol
from shoppilot.tools import ToolContext

type AfterSalesGraph = CompiledStateGraph[AfterSalesState, ToolContext, TurnInput, AfterSalesState]

_EDGES: dict[FsmState, tuple[FsmState, ...]] = {
    "INIT": ("IDENTIFY_ORDER",),
    "IDENTIFY_ORDER": ("IDENTIFY_ORDER", "CHECK_ELIGIBILITY"),
    "CHECK_ELIGIBILITY": (
        "IDENTIFY_ORDER",
        "CHECK_ELIGIBILITY",
        "AWAITING_USER_CONFIRM",
        "ESCALATED",
    ),
    "AWAITING_USER_CONFIRM": ("IDENTIFY_ORDER", "CHECK_ELIGIBILITY", "EXECUTE_MUTATION"),
    "EXECUTE_MUTATION": ("EXECUTE_MUTATION", "CHECK_ELIGIBILITY", "SETTLED", "ESCALATED"),
    "SETTLED": (),
    "ESCALATED": (),
}


def route_by_fsm_state(state: AfterSalesState) -> FsmState:
    node = state.get("fsm_state")
    index = state.get("turn_index")
    if type(index) is not int or index < 1 or not (state.get("user_message") or "").strip():
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "新消息和轮次无效。")
    if node is None and index == 1 and "session_id" not in state:
        return "INIT"
    if node is None or node not in _EDGES or node == "EXECUTE_MUTATION":
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "会话执行点无效或有待恢复的写入。")
    prior = state.get("turn_trace")
    if prior is None or prior.get("turn_index") != index - 1:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "会话轮次不连续。")
    return node


def _next(state: AfterSalesState) -> str:
    return END if state["reply"] else state["fsm_state"]


def build_after_sales_graph(
    model: ChatModelProtocol,
    *,
    checkpointer: Checkpointer = None,
    settings: Settings | None = None,
    binder: StateToolBinder | None = None,
) -> AfterSalesGraph:
    config = settings or Settings()
    tools = copy(binder) if binder is not None else StateToolBinder()
    tools.middleware = ToolGuardrailMiddleware(config)
    output = OutputComplianceGuard(
        config, reviewer=ModelComplianceReviewer(model) if config.llm_guard_model is None else None
    )
    graph = StateGraph(
        AfterSalesState,
        context_schema=ToolContext,
        input_schema=TurnInput,
        output_schema=AfterSalesState,
    )

    def register(name: FsmState) -> None:
        def visit(state: AfterSalesState) -> AfterSalesState:
            runtime = get_runtime(ToolContext)
            actor = runtime.context.actor_user_id
            thread = get_config().get("configurable", {}).get("thread_id")
            if not actor or not isinstance(thread, str) or not thread.strip():
                raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "缺少买家身份或会话标识。")
            if state.get("user_id", actor) != actor or state.get("session_id", thread) != thread:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
            current = state.copy()
            current["user_id"], current["session_id"] = actor, thread
            visit = Visit(current, name, model, tools, runtime.context, limit, output)
            if not visit.admit_input(config.guardrail_max_input_chars):
                return visit.finish()
            return run_node(visit)

        graph.add_node(name, visit, input_schema=AfterSalesState)

    limit = config.max_tool_steps_per_turn
    for name, targets in _EDGES.items():
        register(name)
        graph.add_conditional_edges(name, _next, [*targets, END])
    graph.add_conditional_edges(
        START, route_by_fsm_state, [name for name in _EDGES if name != "EXECUTE_MUTATION"]
    )
    return graph.compile(checkpointer=checkpointer).with_config(
        {"recursion_limit": config.fsm_recursion_limit}
    )


def invoke_after_sales_turn(
    graph: AfterSalesGraph,
    turn: TurnInput,
    config: RunnableConfig,
    context: ToolContext,
    *,
    prior: StateSnapshot | None = None,
) -> AfterSalesState:
    """Resume interrupted work before LangGraph can replace it with a fresh input."""
    if graph.checkpointer:
        if prior is None:
            prior = graph.get_state(config)
        if not prior.values:
            # The input checkpoint is durable before INIT gets a chance to publish identity.
            config = {
                **config,
                "metadata": {**config.get("metadata", {}), "initial_buyer": context.actor_user_id},
            }
        else:
            owner = prior.values.get("user_id")
            initial_task = (
                owner is None
                and "fsm_state" not in prior.values
                and "turn_trace" not in prior.values
                and prior.values.get("turn_index") == 1
                and prior.next == ("INIT",)
            )
            if initial_task and prior.metadata:
                owner = prior.metadata.get("initial_buyer")
            if not owner or owner != context.actor_user_id:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
            if not initial_task and prior.values.get("fsm_state") not in _EDGES:
                raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "会话缺少有效执行点。")
            if prior.values.get("turn_index") != turn["turn_index"] - 1:
                raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "会话轮次不连续。")
            if prior.next:
                resumed = cast(
                    AfterSalesState, graph.invoke(None, config, context=context, durability="sync")
                )
                # A message sent before this confirmation card cannot authorize its terms.
                if resumed["fsm_state"] == "AWAITING_USER_CONFIRM":
                    return resumed
    # LangGraph types its mapping output generically even with a declared output_schema.
    return cast(
        AfterSalesState,
        graph.invoke(
            turn, config, context=context, durability="sync" if graph.checkpointer else None
        ),
    )


def run_after_sales_segment(
    state: AfterSalesState,
    model: ChatModelProtocol | None,
    context: ToolContext,
    settings: Settings,
    *,
    allowed: frozenset[str],
    budget: int,
    parent_risk: InjectionRisk,
    specialist_facts: str | None = None,
    single_step: bool = False,
) -> tuple[AfterSalesState, OutputFactContext]:
    """Drive the same FSM nodes to a reply or a write barrier, under the parent's checkpoint."""
    if not context.actor_user_id or state.get("user_id") != context.actor_user_id:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到售后事项。")
    commit = model is None
    if commit != bool(state.get("pending_proposal")) or (
        commit and state.get("fsm_state") != "EXECUTE_MUTATION"
    ):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "售后提案执行点无效。")
    binder = StateToolBinder()
    binder.permission_limit = allowed
    binder.middleware = ToolGuardrailMiddleware(settings)
    templates = OutputComplianceGuard(settings)
    for _ in range(settings.fsm_recursion_limit):
        visit = Visit(
            state,
            state.get("fsm_state", "INIT"),
            model,
            binder,
            context,
            budget,
            templates,
            specialist_facts,
            draft_only=True,
        )
        if single_step and len(visit.previous) >= settings.fsm_recursion_limit:
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "售后步骤超出本轮上限。")
        if not visit.admit_input(settings.guardrail_max_input_chars):
            state = visit.finish()
            break
        if parent_risk == "high" or visit.state.get("injection_risk", "none") == "none":
            visit.state["injection_risk"] = parent_risk
        if visit.state.get("injection_risk") != "none":
            visit.state["output_strict_mode"] = True
        state = run_node(visit)
        if single_step or state.get("pending_proposal") or state["reply"]:
            break
        if commit and state["fsm_state"] == "CHECK_ELIGIBILITY":
            visit.wait(fallback_reply="订单或报价已变化，请重新核验后确认。", event="recheck")
            state = visit.finish()
            break
    else:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "售后步骤超出本轮上限。")
    raw = state.get("eligibility_result") or {}
    details = raw.get("facts")
    goods = details.get("refund_cents") if isinstance(details, dict) else None
    return state, visit.output_facts(goods if type(goods) is int else None)
