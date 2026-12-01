"""Checkpointed planning, parallel specialist preparation and serial business settlement."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, TypedDict, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import get_runtime
from langgraph.types import Send
from pydantic import JsonValue, ValidationError
from sqlalchemy.orm import Session

from shoppilot.agents.after_sales_agent import AfterSalesAgent, commit_after_sales_proposal
from shoppilot.agents.aggregator import ModelFor, ResponseAggregator
from shoppilot.agents.base import (
    DomainToolRunner,
    SpecialistContext,
    SpecialistResult,
    SpecialistRunner,
)
from shoppilot.agents.dispute_agent import DisputeAgent, commit_dispute_proposal
from shoppilot.agents.order_agent import OrderAgent, commit_order_proposal
from shoppilot.agents.sales_agent import SalesAgent
from shoppilot.config import Settings
from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatRequest, FsmTurnTrace
from shoppilot.contracts.guardrail import InjectionRisk
from shoppilot.contracts.multi_agent import (
    AgentDomain,
    SpecialistTrace,
    SubtaskOutput,
    SubtaskSlot,
    SubtaskSpec,
    SupervisorTurnTrace,
    TaskDispatchPlan,
)
from shoppilot.contracts.multimodal import ImageAttachment, VisualEvidence
from shoppilot.contracts.tool_scope import DOMAIN_ALLOWED_TOOLS
from shoppilot.contracts.tools import ToolResult
from shoppilot.graphs.checkpointer import session_turn_lock
from shoppilot.guardrails.audit import record_guardrail_audit
from shoppilot.guardrails.input_guard import InputGuard, wrap_untrusted_text
from shoppilot.guardrails.tool_guard import ToolGuardContext
from shoppilot.multimodal import VisionEvidenceParserProtocol
from shoppilot.services.queries_orders import get_user
from shoppilot.tools import ToolContext

type Wire = dict[str, JsonValue]
type TaskMap = dict[str, Wire]


def _merge_tasks(previous: TaskMap, changes: TaskMap) -> TaskMap:
    return previous | changes


def _turn_outputs[T](previous: dict[str, T], changes: dict[str, T]) -> dict[str, T]:
    # Admission is serial and sends an empty update to start each new buyer turn.
    return previous | changes if changes else {}


class ExecutionContext(TypedDict):
    recovering_write: bool


class TurnInput(TypedDict):
    user_id: str
    session_id: str
    user_message: str
    turn_index: int
    attachments: list[Wire]


class SupervisorState(TypedDict, total=False):
    user_id: str
    session_id: str
    user_message: str
    turn_index: int
    attachments: list[Wire]
    messages: list[dict[str, str]]
    subtask_slots: Annotated[TaskMap, _merge_tasks]
    active_subtask_ids: list[str]
    turn_plan: Wire | None
    visual_evidences: list[Wire]
    subtask_outputs: Annotated[TaskMap, _turn_outputs]
    worker_calls: Annotated[dict[str, list[Wire]], _turn_outputs]
    session_write_count: int
    injection_risk: InjectionRisk
    output_strict_mode: bool
    reply: str
    turn_trace: Wire
    remaining: list[str]
    batch: list[str]
    notice: str
    invalid_attachment: bool


class WorkerInput(TypedDict):
    slot: Wire
    spec: Wire
    session_id: str
    user_id: str
    user_message: str
    turn_index: int
    images: list[Wire]
    quota: int
    risk: InjectionRisk


def _available(slot: Wire) -> bool:
    return slot["status"] in ("active", "awaiting_user", "error")


def _route_batch(state: SupervisorState) -> list[Send]:
    plan = TaskDispatchPlan.model_validate(state["turn_plan"])
    specs = {s.subtask_id: s for s in plan.subtasks}
    sends = []
    for key in state["batch"]:
        spec = specs[key]
        packet = WorkerInput(
            slot=state["subtask_slots"][key],
            spec=spec.model_dump(mode="json"),
            session_id=state["session_id"],
            user_id=state["user_id"],
            turn_index=state["turn_index"],
            user_message=state["user_message"],
            quota=state["session_write_count"],
            risk=state["injection_risk"],
            images=state["visual_evidences"] if spec.domain in ("dispute", "after_sales") else [],
        )
        sends.append(Send(f"{spec.domain}_worker", packet))
    return sends


def _pending(state: SupervisorState) -> SubtaskSlot | None:
    if not state.get("turn_plan"):
        return None
    plan = TaskDispatchPlan.model_validate(state["turn_plan"])
    for spec in plan.subtasks:
        slot = SubtaskSlot.model_validate(state["subtask_slots"][spec.subtask_id])
        if slot.domain_state.get("pending_proposal"):
            return slot
    return None


def _has_write_to_recover(state: SupervisorState) -> bool:
    if state.get("turn_trace", {}).get("turn_index") != state.get("turn_index"):
        return False
    return _pending(state) is not None or any(
        output.get("mutation_receipt") for output in state.get("subtask_outputs", {}).values()
    )


def _next(state: SupervisorState) -> str:
    if state["remaining"]:
        return "schedule"
    return "commit_worker" if _pending(state) else "aggregate"


def _publish(result: SpecialistResult) -> SupervisorState:
    key = result.slot.subtask_id
    update = SupervisorState(subtask_slots={key: result.slot.model_dump(mode="json")})
    if result.output is not None:
        update["subtask_outputs"] = {key: result.output.model_dump(mode="json")}
    return update


def _specialist_trace(state: SupervisorState, output: SubtaskOutput) -> SpecialistTrace:
    key = output.subtask_id
    calls = tuple(ToolResult.model_validate(r) for r in state["worker_calls"].get(key, []))
    if output.domain == "after_sales":
        slot = SubtaskSlot.model_validate(state["subtask_slots"][key])
        if raw := slot.domain_state.get("turn_trace"):
            fsm = FsmTurnTrace.model_validate(raw)
            if fsm.turn_index == state["turn_index"]:
                calls = tuple(call.result for node in fsm.nodes for call in node.calls)
    return SpecialistTrace(
        subtask_id=key,
        domain=output.domain,
        status=output.status,
        calls=calls,
        error_code=output.error_code,
    )


class Supervisor:
    def __init__(
        self,
        session_factory: Callable[[], Session],
        checkpointer: SqliteSaver,
        model_for: ModelFor,
        settings: Settings,
        *,
        vision_parser: VisionEvidenceParserProtocol,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        policy: PolicyConfig | None = None,
    ) -> None:
        self.sessions = session_factory
        self.models = model_for
        self.settings = settings
        self.clock = clock
        self.policy = policy
        self.vision = vision_parser
        self.aggregator = ResponseAggregator(settings, model_for)
        self.workers: dict[AgentDomain, SpecialistRunner] = {
            "after_sales": AfterSalesAgent(),
            "sales": SalesAgent(),
            "order": OrderAgent(),
            "dispute": DisputeAgent(),
        }
        graph = StateGraph(SupervisorState, input_schema=TurnInput, context_schema=ExecutionContext)
        for name, node in (
            ("admit", self._admit),
            ("planner", self._plan),
            ("schedule", self._schedule),
            ("commit_worker", self._commit),
            ("aggregate", self._aggregate),
        ):
            graph.add_node(name, node, input_schema=SupervisorState)
        graph.add_edge(START, "admit")
        graph.add_conditional_edges("admit", self._after_admission, ["planner", "aggregate"])
        graph.add_conditional_edges("planner", _next, ["schedule", "aggregate"])
        graph.add_conditional_edges("schedule", _route_batch)
        # All Sends in a superstep finish before this fan-in node schedules the next batch.
        graph.add_node("collect", self._collect, input_schema=SupervisorState)
        for domain in self.workers:
            worker_name = f"{domain}_worker"
            graph.add_node(worker_name, self._work, input_schema=WorkerInput)
            graph.add_edge(worker_name, "collect")
        graph.add_conditional_edges("collect", _next, ["schedule", "commit_worker", "aggregate"])
        graph.add_conditional_edges("commit_worker", _next, ["commit_worker", "aggregate"])
        graph.add_edge("aggregate", END)
        self.graph = graph.compile(checkpointer=checkpointer)

    def turn(self, request: ChatRequest) -> SupervisorState:
        config: RunnableConfig = {"configurable": {"thread_id": request.session_id}}
        with session_turn_lock(request.session_id):
            with self.sessions() as session:
                if get_user(session, request.user_id) is None:
                    raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
            previous = self.graph.get_state(config)
            if previous.values or previous.next:
                owner = previous.values.get("user_id")
                if owner is None and previous.metadata:
                    owner = previous.metadata.get("initial_buyer")
                if owner != request.user_id:
                    raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
            else:
                config["metadata"] = {"initial_buyer": request.user_id}
            incoming = (
                None
                if previous.next
                else TurnInput(
                    user_id=request.user_id,
                    session_id=request.session_id,
                    user_message=request.message,
                    turn_index=previous.values.get("turn_index", 0) + 1,
                    attachments=[a.model_dump(mode="json") for a in request.attachments],
                )
            )
            prior = cast(SupervisorState, previous.values)
            recovering_write = bool(previous.next) and _has_write_to_recover(prior)
            state = cast(
                SupervisorState,
                self.graph.invoke(
                    incoming,
                    config,
                    context=ExecutionContext(recovering_write=recovering_write),
                    durability="sync",
                ),
            )
            if state["invalid_attachment"]:
                raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, state["reply"])
            return state

    def _admit(self, state: SupervisorState) -> SupervisorState:
        gate = InputGuard.inspect_user_input(
            state["user_message"], max_chars=self.settings.guardrail_max_input_chars
        )
        images: list[VisualEvidence] = []
        notice = ""
        invalid_attachment = False
        if not gate.decision.allowed:
            with self.sessions() as session:
                record_guardrail_audit(
                    session,
                    session_id=state["session_id"],
                    decision=gate.decision,
                    blocked_content=state["user_message"],
                )
            notice = gate.decision.detail or "当前请求无法办理，请说明您希望办理的业务。"
        else:
            try:
                images = [
                    self.vision.parse(ImageAttachment.model_validate(a))
                    for a in state["attachments"]
                ]
            except ShopPilotDomainError as exc:
                if exc.error_code != ErrorCode.VALIDATION_ERROR:
                    raise
                # Finish this rejected turn before surfacing the transport error to its caller.
                invalid_attachment = True
                notice = exc.message
        risks = [gate.injection_risk, *(i.injection_risk for i in images)]
        risk: InjectionRisk = (
            "high" if "high" in risks else "medium" if "medium" in risks else "none"
        )
        return SupervisorState(
            notice=notice,
            invalid_attachment=invalid_attachment,
            worker_calls={},
            turn_plan=None,
            user_message=gate.sanitized_text,
            attachments=[],
            session_write_count=state.get("session_write_count", 0),
            subtask_outputs={},
            remaining=[],
            batch=[],
            injection_risk=risk,
            reply="",
            output_strict_mode=risk != "none",
            visual_evidences=[i.model_dump(mode="json") for i in images],
            turn_trace=SupervisorTurnTrace(
                turn_index=state["turn_index"], guardrail_events=(gate.decision,)
            ).model_dump(mode="json"),
        )

    @staticmethod
    def _after_admission(state: SupervisorState) -> str:
        return "aggregate" if state["notice"] else "planner"

    def _plan(self, state: SupervisorState) -> SupervisorState:
        slots = state.get("subtask_slots", {})
        summary = [
            {k: slot.get(k) for k in ("subtask_id", "domain", "goal", "status", "order_id")}
            for slot in slots.values()
        ]
        try:
            reply = (
                self.models("planner")
                .bind_tools(())
                .invoke(
                    [
                        (
                            "system",
                            "拆解为 sales 导购、order 履约、after_sales 售后或 dispute 争议。"
                            "只传本域需要的线索。续办沿用事项 ID，新事项使用新 ID。含糊时澄清。"
                            "多张确认卡无法区分时先澄清。只有买家明确放弃才关闭其事项。",
                        ),
                        (
                            "user",
                            wrap_untrusted_text(
                                "tool_fact",
                                json.dumps(
                                    {
                                        "事项": summary,
                                        "最近对话": state.get("messages", [])[-6:],
                                        "本轮图片类型": [
                                            i["kind"] for i in state["visual_evidences"]
                                        ],
                                    },
                                    ensure_ascii=False,
                                ),
                            ),
                        ),
                        ("user", wrap_untrusted_text("buyer_message", state["user_message"])),
                    ],
                    response_schema=TaskDispatchPlan,
                )
            )
            plan = reply.parse_structured(TaskDispatchPlan)
            if any(k not in slots or not _available(slots[k]) for k in plan.abandoned_subtask_ids):
                raise ValueError("Only an open task may be abandoned.")
            for spec in plan.subtasks:
                slot = slots.get(spec.subtask_id)
                if slot and (slot["domain"] != spec.domain or not _available(slot)):
                    raise ValueError("Task identity cannot be rebound.")
        except (ValueError, TimeoutError, ShopPilotDomainError) as exc:
            if (
                isinstance(exc, ShopPilotDomainError)
                and exc.error_code != ErrorCode.LLM_UNAVAILABLE
            ):
                raise
            plan = TaskDispatchPlan(
                action="clarify", clarification_question="请说明您想继续办理哪一项业务。"
            )
        updated: TaskMap = {}
        outputs: TaskMap = {}
        for key in plan.abandoned_subtask_ids:
            closed = SubtaskSlot.model_validate(slots[key]).model_copy(
                update={"status": "abandoned", "domain_state": {}}
            )
            result = SubtaskOutput(
                subtask_id=key,
                domain=closed.domain,
                status="abandoned",
                draft_message="已停止办理这项请求。",
            )
            updated[key], outputs[key] = (
                closed.model_dump(mode="json"),
                result.model_dump(mode="json"),
            )
        for spec in plan.subtasks:
            previous = slots.get(spec.subtask_id)
            slot_data = (
                SubtaskSlot.model_validate(previous)
                if previous
                else SubtaskSlot(
                    subtask_id=spec.subtask_id, domain=spec.domain, goal=spec.goal, status="active"
                )
            )
            updated[spec.subtask_id] = slot_data.model_copy(
                update={"goal": spec.goal, "status": "active"}
            ).model_dump(mode="json")
        return SupervisorState(
            turn_plan=plan.model_dump(mode="json"),
            subtask_slots=updated,
            subtask_outputs=outputs,
            notice=plan.clarification_question or "",
            remaining=[s.subtask_id for s in plan.subtasks],
        )

    def _schedule(self, state: SupervisorState) -> SupervisorState:
        keys = state["remaining"]
        batch: list[str] = []
        has_writer = False
        for key in keys:
            writer = state["subtask_slots"][key]["domain"] != "sales"
            if len(batch) == self.settings.max_parallel_subtasks or (writer and has_writer):
                break
            batch.append(key)
            has_writer |= writer
        return SupervisorState(batch=batch, remaining=keys[len(batch) :])

    def _tools(
        self,
        session: Session,
        slot: SubtaskSlot,
        buyer: str,
        thread: str,
        quota: int,
        risk: InjectionRisk,
    ) -> DomainToolRunner:
        context = ToolContext(session, actor_user_id=buyer, now=self.clock(), policy=self.policy)
        names = DOMAIN_ALLOWED_TOOLS[slot.domain]
        if slot.domain_state.get("pending_proposal"):
            guard = ToolGuardContext.from_slot(
                slot,
                session_id=thread,
                actor_user_id=buyer,
                allowed_tools=names,
                session_write_count=quota,
                injection_risk=risk,
            )
        else:
            guard = ToolGuardContext(
                slot=slot,
                session_id=thread,
                actor_user_id=buyer,
                allowed_tools=names,
                session_write_count=quota,
                injection_risk=risk,
                fsm_state="INIT",
            )
        return DomainToolRunner(
            context, guard, self.settings, budget=self.settings.max_tool_steps_per_turn
        )

    def _work(self, state: WorkerInput) -> SupervisorState:
        spec = SubtaskSpec.model_validate(state["spec"])
        slot = SubtaskSlot.model_validate(state["slot"])
        with self.sessions() as session:
            tools = self._tools(
                session,
                slot,
                state["user_id"],
                state["session_id"],
                state["quota"],
                state["risk"],
            )
            try:
                context = SpecialistContext(
                    spec,
                    state["user_message"],
                    tuple(VisualEvidence.model_validate(i) for i in state["images"]),
                    tools,
                    self.models((spec.domain, spec.subtask_id)),
                    state["turn_index"],
                )
                result = self.workers[spec.domain].run(context)
            except (TimeoutError, ValidationError, ShopPilotDomainError) as exc:
                code = (
                    exc.error_code
                    if isinstance(exc, ShopPilotDomainError)
                    else ErrorCode.LLM_UNAVAILABLE
                )
                result = SpecialistResult(
                    slot.model_copy(update={"status": "error"}),
                    SubtaskOutput(
                        domain=spec.domain,
                        subtask_id=spec.subtask_id,
                        status="error",
                        error_code=code,
                        draft_message="该事项暂时无法完成，请稍后重试。",
                    ),
                )
        update = _publish(result)
        update["worker_calls"] = {spec.subtask_id: [r.model_dump(mode="json") for r in tools.calls]}
        return update

    @staticmethod
    def _collect(state: SupervisorState) -> SupervisorState:
        return SupervisorState(batch=[])

    def _commit(self, state: SupervisorState) -> SupervisorState:
        slot = _pending(state)
        if slot is None:
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "缺少待提交提案。")
        with self.sessions() as session:
            tools = self._tools(
                session,
                slot,
                state["user_id"],
                state["session_id"],
                state["session_write_count"],
                state["injection_risk"],
            )
            settle = {
                "order": commit_order_proposal,
                "dispute": commit_dispute_proposal,
                "after_sales": commit_after_sales_proposal,
            }[slot.domain]
            # An acknowledgement failure must escape so LangGraph retains this very task.
            result = settle(tools)
        update = _publish(result)
        if tools.calls:
            update["worker_calls"] = {
                slot.subtask_id: [
                    *state["worker_calls"].get(slot.subtask_id, []),
                    *(r.model_dump(mode="json") for r in tools.calls),
                ]
            }
        if result.output and result.output.mutation_receipt and result.output.mutation_receipt.ok:
            # Even a replay is the first settlement in this parent checkpoint lineage.
            update["session_write_count"] = state["session_write_count"] + 1
        return update

    def _aggregate(self, state: SupervisorState) -> SupervisorState:
        raw_plan = state["turn_plan"]
        plan = TaskDispatchPlan.model_validate(raw_plan) if raw_plan else None
        ids = (
            [s.subtask_id for s in plan.subtasks] + list(plan.abandoned_subtask_ids) if plan else []
        )
        outputs = [SubtaskOutput.model_validate(state["subtask_outputs"][key]) for key in ids]
        strict = state["output_strict_mode"] or any(
            o.structured_facts.get("injection_risk") in ("medium", "high")
            or o.structured_facts.get("strict_mode")
            for o in outputs
        )
        with self.sessions() as session:
            reply, decisions = self.aggregator.render(
                outputs,
                notice=state["notice"],
                strict=strict,
                templates_only=get_runtime(ExecutionContext).context["recovering_write"]
                or plan is None,
                session=session,
                session_id=state["session_id"],
            )
        trace = SupervisorTurnTrace.model_validate(state["turn_trace"])
        traces = tuple(_specialist_trace(state, o) for o in outputs)
        final = SupervisorTurnTrace(
            turn_index=state["turn_index"],
            plan=plan,
            subtasks=traces,
            guardrail_events=(*trace.guardrail_events, *decisions),
        )
        history = list(state.get("messages", []))
        if state["user_message"]:
            history.append({"role": "user", "content": state["user_message"]})
        history.append({"role": "assistant", "content": reply})
        return SupervisorState(
            reply=reply,
            turn_trace=final.model_dump(mode="json"),
            messages=history,
            worker_calls={},
            output_strict_mode=strict,
            active_subtask_ids=[
                k for k, v in state.get("subtask_slots", {}).items() if _available(v)
            ],
        )
