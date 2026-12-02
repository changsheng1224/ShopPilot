"""Checkpointed planning, parallel specialist preparation and serial business settlement."""

import json
import threading
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from typing import Annotated, NotRequired, TypedDict, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import get_runtime
from langgraph.types import Command, Send, interrupt
from pydantic import JsonValue, ValidationError
from sqlalchemy.orm import Session

from shoppilot.agents.after_sales_agent import (
    AfterSalesAgent,
    commit_after_sales_proposal,
    save_after_sales_slot,
)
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
from shoppilot.contracts.guardrail import GuardrailDecision, InjectionRisk
from shoppilot.contracts.handoff import (
    HumanDecideRequest,
    HumanDecisionAuditDTO,
    SessionOwnershipDTO,
)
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
from shoppilot.contracts.task_stack import EntityClues, EntryContext, TaskFrame
from shoppilot.contracts.tool_scope import DOMAIN_ALLOWED_TOOLS
from shoppilot.contracts.tools import RecordedToolCall, ToolResult
from shoppilot.db.models import SupportSession
from shoppilot.events.wakeup import prepare_service_resume, task_facts
from shoppilot.graphs.checkpointer import session_turn_lock
from shoppilot.graphs.entry_guard import entry_for_turn, explicit_order_switch
from shoppilot.graphs.legacy_checkpoint import LegacyTurn, read_legacy_turn
from shoppilot.guardrails.audit import record_guardrail_audit
from shoppilot.guardrails.input_guard import InputGuard, wrap_untrusted_text
from shoppilot.guardrails.tool_guard import ToolGuardContext
from shoppilot.handoff.gate import (
    BuyerAdmission,
    admit_buyer_turn,
    apply_human_decision,
    handoff_trigger_from_state,
    remember_buyer_message,
    run_prepare_handoff,
)
from shoppilot.handoff.ownership import (
    append_session_message,
    ownership_snapshot,
    resolve_session,
)
from shoppilot.handoff.triggers import note_planning_outcome
from shoppilot.llm.provider import ChatModelProtocol, DeferredChatModel
from shoppilot.multimodal import VisionEvidenceParserProtocol
from shoppilot.multimodal.parser import validate_image
from shoppilot.services.queries_orders import get_user
from shoppilot.state import (
    Arrangement,
    TaskStack,
    absorb_completed,
    active_ids,
    arrange_turn,
    load_stack,
    push_frame,
    read_events,
    stack_payload,
)
from shoppilot.tools import ToolContext

type Wire = dict[str, JsonValue]
type TaskMap = dict[str, Wire]

# Two sessions can finish a turn together. SQLite deadlocks if both read, then both write.
_reply_write = threading.Lock()


def _merge_tasks(previous: TaskMap, changes: TaskMap) -> TaskMap:
    return previous | changes


def _turn_outputs[T](previous: dict[str, T], changes: dict[str, T]) -> dict[str, T]:
    # Admission is serial and sends an empty update to start each new buyer turn.
    return previous | changes if changes else {}


def _retain_slot(before: SubtaskSlot, slot: SubtaskSlot) -> SubtaskSlot:
    retained = {
        key: before.domain_state[key]
        for key in ("active_binding", "service_task_id")
        if key in before.domain_state and key not in slot.domain_state
    }
    if not retained:
        return slot
    return slot.model_copy(update={"domain_state": {**slot.domain_state, **retained}})


def _retain_binding(before: SubtaskSlot, result: SpecialistResult) -> SpecialistResult:
    return SpecialistResult(_retain_slot(before, result.slot), result.output)


class ExecutionContext(TypedDict):
    recovering_write: bool


class TurnInput(TypedDict):
    user_id: str
    session_id: str
    user_message: str
    turn_index: int
    attachments: list[Wire]
    entry_context: Wire | None
    explicit_entry: Wire | None
    handoff_request: NotRequired[Wire | None]
    handoff_prepared: NotRequired[bool]
    pending_service_tasks: NotRequired[list[Wire]]
    frames: NotRequired[TaskMap]
    active_frame_id: NotRequired[str | None]
    frame_stack: NotRequired[list[str]]
    co_active_frame_ids: NotRequired[list[str]]
    subtask_slots: NotRequired[Annotated[TaskMap, _merge_tasks]]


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
    published_subtasks: Annotated[TaskMap, _merge_tasks]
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
    frames: TaskMap
    active_frame_id: str | None
    frame_stack: list[str]
    co_active_frame_ids: list[str]
    write_events: list[list[int | str]]
    resume_prompt: str
    disambiguation: Wire | None
    entry_context: Wire | None
    explicit_entry: Wire | None
    handoff_request: Wire | None
    handoff_prepared: bool
    handoff_id: str | None
    handoff_context: Wire
    ownership_state: str | None
    pending_service_tasks: list[Wire]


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


def _can_finish_saved_write(state: SupervisorState, next_nodes: tuple[str, ...]) -> bool:
    # Unprepared batches can still produce fresh model output requiring normal review.
    if state.get("remaining") or any(
        name.endswith("_worker") and name != "commit_worker" for name in next_nodes
    ):
        return False
    if state.get("turn_trace", {}).get("turn_index") != state.get("turn_index"):
        return False
    for key in state.get("active_subtask_ids", []):
        slot = SubtaskSlot.model_validate(state["subtask_slots"][key])
        if (
            slot.domain == "after_sales"
            and slot.domain_state.get("turn_index") == state["turn_index"]
            and slot.domain_state.get("mutation_receipt")
        ):
            return True
    return _pending(state) is not None or any(
        output.get("mutation_receipt") for output in state.get("subtask_outputs", {}).values()
    )


def _next(state: SupervisorState) -> str:
    if handoff_trigger_from_state(state) is not None and not state.get("handoff_prepared"):
        return "prepare_handoff"
    if state["turn_plan"] and not state["subtask_outputs"]:
        plan = TaskDispatchPlan.model_validate(state["turn_plan"])
        if (
            len(plan.subtasks) == 1
            and plan.subtasks[0].domain == "after_sales"
            and not plan.abandoned_subtask_ids
        ):
            return "commit_worker" if _pending(state) else "single_after_sales"
    if _pending(state):
        return "commit_worker"
    return "schedule" if state["remaining"] else "aggregate"


def _publish(result: SpecialistResult) -> SupervisorState:
    key = result.slot.subtask_id
    update = SupervisorState(subtask_slots={key: result.slot.model_dump(mode="json")})
    if result.output is not None:
        update["subtask_outputs"] = {key: result.output.model_dump(mode="json")}
    return update


def _specialist_trace(state: SupervisorState, output: SubtaskOutput) -> SpecialistTrace:
    key = output.subtask_id
    # Checkpoints written before stage-tagged diagnostics contain bare execution receipts.
    calls = tuple(
        RecordedToolCall.model_validate(raw)
        if "stage" in raw
        else RecordedToolCall(stage="execute", result=ToolResult.model_validate(raw))
        for raw in state["worker_calls"].get(key, [])
    )
    events = tuple(
        GuardrailDecision.model_validate(call.result.facts["guardrail_event"])
        for call in calls
        if "guardrail_event" in call.result.facts
    )
    if output.domain == "after_sales":
        slot = SubtaskSlot.model_validate(state["subtask_slots"][key])
        if raw := slot.domain_state.get("turn_trace"):
            fsm = FsmTurnTrace.model_validate(raw)
            if fsm.turn_index == state["turn_index"]:
                calls = tuple(call for node in fsm.nodes for call in node.calls)
                events = tuple(event for node in fsm.nodes for event in node.guardrail_events)
    return SpecialistTrace(
        subtask_id=key,
        domain=output.domain,
        status=output.status,
        calls=tuple(call.result for call in calls),
        prepare_call_indices=tuple(i for i, call in enumerate(calls) if call.stage == "prepare"),
        guardrail_events=events,
        error_code=output.error_code,
    )


def _completed_trace(
    state: SupervisorState,
    outputs: Iterable[SubtaskOutput],
    plan: TaskDispatchPlan | None,
    decisions: Sequence[GuardrailDecision] = (),
) -> SupervisorTurnTrace:
    admitted = SupervisorTurnTrace.model_validate(state["turn_trace"])
    subtasks = tuple(_specialist_trace(state, output) for output in outputs)
    return SupervisorTurnTrace(
        turn_index=state["turn_index"],
        plan=plan,
        subtasks=subtasks,
        guardrail_events=(
            *admitted.guardrail_events,
            *(event for subtask in subtasks for event in subtask.guardrail_events),
            *decisions,
        ),
    )


def _public_output(output: SubtaskOutput, text: str, slot: SubtaskSlot) -> Wire:
    facts = {
        key: value
        for key, value in output.structured_facts.items()
        if key
        in (
            "orders",
            "order",
            "shipments",
            "eligibility",
            "skus",
            "quotes",
            "stock_alternatives",
            "missing_evidence",
            "after_sales",
            "fsm_state",
            "confirmed_cancel_order_id",
            "confirmed_ticket",
        )
    }
    facts.update(
        slot.model_dump(
            mode="json",
            include={"order_id", "item_id", "order_version", "sku_id", "shop_id"},
            exclude_none=True,
        )
    )
    return output.model_copy(
        update={
            "draft_message": text,
            "user_action_needed": text if output.user_action_needed else None,
            "structured_facts": facts,
        }
    ).model_dump(mode="json")


def _restore_unshown_reconfirm(
    stack: TaskStack, outputs: list[SubtaskOutput], shown: dict[str, str]
) -> TaskStack:
    """Keep the reconfirm flag when the guarded reply did not display the card."""
    for output in outputs:
        if not output.draft_message.startswith("请重新确认这项办理"):
            continue
        if "请重新确认这项办理" in shown.get(output.subtask_id, ""):
            continue
        frame = stack.frames.get(output.subtask_id)
        if frame is None:
            continue
        stack = stack.model_copy(
            update={
                "frames": {
                    **stack.frames,
                    frame.frame_id: frame.model_copy(update={"reconfirm_required": True}),
                }
            }
        )
    return stack


def _entry_model(state: SupervisorState) -> EntryContext | None:
    raw = state.get("entry_context")
    return EntryContext.model_validate(raw) if raw else None


def _active_order(state: SupervisorState) -> str | None:
    frames = state.get("frames") or {}
    active = state.get("active_frame_id")
    frame = frames.get(active) if isinstance(active, str) else None
    if not isinstance(frame, dict):
        return None
    binding = frame.get("binding")
    order_id = binding.get("order_id") if isinstance(binding, dict) else None
    return order_id if isinstance(order_id, str) else None


def _annotate_entry(plan: TaskDispatchPlan, entry: EntryContext | None) -> TaskDispatchPlan:
    if entry is None:
        return plan
    specs = tuple(_entry_facts(spec, entry) for spec in plan.subtasks)
    if specs == plan.subtasks:
        return plan
    return plan.model_copy(update={"subtasks": specs})


def _entry_facts(spec: SubtaskSpec, entry: EntryContext) -> SubtaskSpec:
    if spec.domain != "sales" or entry.entry_type not in ("product", "shop"):
        return spec
    facts = dict(spec.shared_facts)
    if entry.entry_type == "shop":
        if entry.shop_id is not None:
            facts["shop_id"] = entry.shop_id
    else:
        if entry.product_id is not None:
            facts["product_id"] = entry.product_id
        if entry.sku_id is not None:
            facts["sku_id"] = entry.sku_id
        if entry.shop_id is not None:
            facts["shop_id"] = entry.shop_id
    if facts == spec.shared_facts:
        return spec
    return spec.model_copy(update={"shared_facts": facts})


_PLAN_SYSTEM = (
    "拆解为 sales 导购、order 履约、after_sales 售后或 dispute 争议。"
    "只传本域需要的线索。续办沿用事项 ID，新事项使用新 ID。含糊时澄清。"
    "继续当前事项用 continue，插话新事项用 interrupt_push，"
    "切回挂起事项用 resume_frame，结束事项用 close_frame。"
    "挂起帧的 status 为 suspended。切回挂起帧必须使用 resume_frame，禁止对挂起帧使用 continue。"
    "completed、escalated、abandoned 表示事项已关闭，禁止复用其 ID。"
    "仅查询已结案或已升级的售后进度可沿用其 ID。新的业务使用新 ID。"
    "多张确认卡无法区分时先澄清。只有买家明确放弃才关闭其事项。"
    "entity_clues 只从买家本轮原文提取：明确订单号写入 explicit_order_id，"
    "子项写入 explicit_item_id，商品、规格、价格、状态和时间分别写入对应字段。"
    "没有的线索留空。不要把会话入口里的订单号写成买家没有提及的 explicit_order_id。"
)
_RESUME_PREFIX = "是否继续办理此前挂起的"


def _planner_messages(stack: TaskStack, state: SupervisorState) -> list[tuple[str, str]]:
    entry = _entry_model(state)
    payload = {
        "frames": [_frame_view(frame) for frame in stack.frames.values()],
        "active_frame_id": stack.active_frame_id,
        "frame_stack": list(stack.frame_stack),
        "entry_context": entry.model_dump(mode="json", exclude_none=True) if entry else None,
        "最近对话": state.get("messages", [])[-6:],
        "本轮图片类型": [image["kind"] for image in state["visual_evidences"]],
        "pending_service_tasks": task_facts(list(state.get("pending_service_tasks") or [])),
    }
    return [
        ("system", _PLAN_SYSTEM),
        ("user", wrap_untrusted_text("tool_fact", json.dumps(payload, ensure_ascii=False))),
        ("user", wrap_untrusted_text("buyer_message", state["user_message"])),
    ]


def _frame_view(frame: TaskFrame) -> dict[str, JsonValue]:
    view: dict[str, JsonValue] = {
        "frame_id": frame.frame_id,
        "domain": frame.domain,
        "goal": frame.goal,
        "status": frame.status,
        "pending_disambiguation": frame.domain_state.get("pending_disambiguation") is True,
    }
    if frame.binding.order_id is not None:
        view["order_id"] = frame.binding.order_id
    if frame.binding.item_id is not None:
        view["item_id"] = frame.binding.item_id
    return view


def _split_resume(notice: str, prompt: str) -> tuple[str, str]:
    if notice.startswith(_RESUME_PREFIX):
        if prompt and prompt != notice:
            return "", f"{notice}\n{prompt}"
        return "", notice or prompt
    if prompt and prompt in notice:
        kept = "\n".join(line for line in notice.split("\n") if line != prompt).strip()
        return kept, prompt
    return notice, prompt


def _explicit_entry(state: SupervisorState) -> EntryContext | None:
    raw = state.get("explicit_entry")
    return EntryContext.model_validate(raw) if raw else None


def _redirect_entry(state: SupervisorState, plan: TaskDispatchPlan) -> TaskDispatchPlan:
    """Only an order page opened on this request can push aside the active frame."""
    entry = _explicit_entry(state)
    inherited = _entry_model(state)
    current = _active_order(state)
    spec = plan.subtasks[0] if len(plan.subtasks) == 1 else None
    if (
        entry is None
        or entry.entry_type != "order"
        or entry.order_id is None
        or spec is None
        or spec.domain == "sales"
        or plan.action == "clarify"
        or current is None
        or current == entry.order_id
    ):
        return _annotate_entry(plan, inherited)
    slots = state.get("subtask_slots", {})
    new_id = spec.subtask_id
    if new_id in slots:
        new_id = f"entry-{entry.order_id}"
    if new_id in slots:
        new_id = f"entry-{entry.order_id}-{state['turn_index']}"
    clues = (spec.entity_clues or EntityClues()).model_copy(
        update={"explicit_order_id": entry.order_id, "explicit_item_id": entry.item_id}
    )
    switched = TaskDispatchPlan(
        action="interrupt_push",
        subtasks=(spec.model_copy(update={"subtask_id": new_id, "entity_clues": clues}),),
    )
    return _annotate_entry(switched, inherited)


class Supervisor:
    def __init__(
        self,
        session_factory: Callable[[], Session],
        checkpointer: SqliteSaver,
        model_for: ModelFor,
        settings: Settings,
        *,
        vision_parser: VisionEvidenceParserProtocol,
        reviewer_model: ChatModelProtocol | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        policy: PolicyConfig | None = None,
    ) -> None:
        self.saver = checkpointer
        self.sessions = session_factory
        self.models = model_for
        self.settings = settings
        self.clock = clock
        self.policy = policy
        self.vision = vision_parser
        self.aggregator = ResponseAggregator(settings, model_for, reviewer_model=reviewer_model)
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
            ("single_after_sales", self._single_after_sales),
            ("commit_worker", self._commit),
            ("aggregate", self._aggregate),
        ):
            graph.add_node(name, node, input_schema=SupervisorState)
        graph.add_node("prepare_handoff", self._prepare_handoff, input_schema=SupervisorState)
        graph.add_node("handoff_wait", self._handoff_wait, input_schema=SupervisorState)
        graph.add_edge("prepare_handoff", "handoff_wait")
        graph.add_edge("handoff_wait", END)
        graph.add_edge(START, "admit")
        graph.add_conditional_edges(
            "admit", self._after_admission, ["planner", "aggregate", "prepare_handoff"]
        )
        graph.add_conditional_edges(
            "planner", _next, ["schedule", "single_after_sales", "aggregate", "prepare_handoff"]
        )
        graph.add_conditional_edges(
            "single_after_sales",
            _next,
            ["single_after_sales", "commit_worker", "aggregate", "prepare_handoff"],
        )
        graph.add_conditional_edges("schedule", _route_batch)
        # All Sends in a superstep finish before this fan-in node schedules the next batch.
        graph.add_node("collect", self._collect, input_schema=SupervisorState)
        for domain in self.workers:
            worker_name = f"{domain}_worker"
            graph.add_node(worker_name, self._work, input_schema=WorkerInput)
            graph.add_edge(worker_name, "collect")
        graph.add_conditional_edges(
            "collect",
            _next,
            ["schedule", "single_after_sales", "commit_worker", "aggregate", "prepare_handoff"],
        )
        graph.add_conditional_edges(
            "commit_worker", _next, ["commit_worker", "schedule", "aggregate", "prepare_handoff"]
        )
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
            saved_entry = previous.values.get("entry_context")
            with self.sessions() as session:
                accepted = entry_for_turn(session, request, saved_entry)
            if "turn_plan" not in previous.values:
                legacy = read_legacy_turn(self.saver, config, request.user_id, request.session_id)
                if legacy:
                    self._import_turn(config, legacy)
                    previous = self.graph.get_state(config)
            entry_wire = accepted.model_dump(mode="json") if accepted is not None else None
            switch = explicit_order_switch(request.entry_context, accepted, saved_entry)
            explicit_wire = switch.model_dump(mode="json") if switch is not None else None
            prior = cast(SupervisorState, previous.values)
            # A handoff pause also leaves next set. That is not a crashed turn.
            interrupted = bool(previous.interrupts)
            resuming_graph = bool(previous.next) and not interrupted
            recovering_write = resuming_graph and _can_finish_saved_write(prior, previous.next)
            if resuming_graph:
                incoming: TurnInput | None = None
            else:
                with self.sessions() as session:
                    admission = admit_buyer_turn(session, self.settings, request)
                    session.commit()
                if not admission.invoke_graph:
                    return self._waiting_state(prior, request, admission)
                request_wire = (
                    admission.handoff_request.model_dump(mode="json")
                    if admission.handoff_request is not None
                    else None
                )
                incoming = TurnInput(
                    user_id=request.user_id,
                    session_id=request.session_id,
                    user_message=request.message,
                    turn_index=previous.values.get("turn_index", 0) + 1,
                    attachments=self._validated_attachments(request),
                    entry_context=entry_wire,
                    explicit_entry=explicit_wire,
                    handoff_request=request_wire,
                    handoff_prepared=False,
                )
                if admission.input_allowed:
                    self._service_resume(request, prior, incoming)
            try:
                state = cast(
                    SupervisorState,
                    self.graph.invoke(
                        incoming,
                        config,
                        context=ExecutionContext(recovering_write=recovering_write),
                        durability="sync",
                    ),
                )
            except GraphInterrupt:
                state = cast(SupervisorState, dict(self.graph.get_state(config).values))
            else:
                snapshot = self.graph.get_state(config)
                if snapshot.interrupts:
                    state = cast(SupervisorState, dict(snapshot.values))
            self._record_reply(request, state.get("reply", ""))
            if state.get("invalid_attachment"):
                raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, state["reply"])
            return state

    def close_buyer_session(self, session_id: str, user_id: str) -> SessionOwnershipDTO:
        with session_turn_lock(session_id):
            with self.sessions() as session:
                row = session.get(SupportSession, session_id)
                if row is None or row.user_id != user_id:
                    raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
                if row.ownership_state != "AI_ACTIVE":
                    raise ShopPilotDomainError(
                        ErrorCode.INVALID_STATE, "该会话不由买家关闭，请等待坐席结束。"
                    )
                closed = resolve_session(session, session_id, "buyer", user_id)
                session.commit()
                return ownership_snapshot(closed)

    def _service_resume(
        self, request: ChatRequest, prior: SupervisorState, incoming: TurnInput
    ) -> None:
        if (
            prior
            and request.resume_service_task_id is None
            and request.wakeup_notification_id is None
        ):
            return
        with self.sessions() as session:
            resumed = prepare_service_resume(
                session, request, new_session=not prior, now=self.clock()
            )
            if resumed.tasks:
                incoming["pending_service_tasks"] = [
                    task.model_dump(mode="json") for task in resumed.tasks
                ]
            if resumed.frame is not None:
                self._resume_stack(prior, incoming, resumed.frame)
            session.commit()

    def _resume_stack(self, prior: SupervisorState, incoming: TurnInput, frame: TaskFrame) -> None:
        stack = self._loaded_stack(prior) if prior else TaskStack()
        key = frame.frame_id
        existing = stack.frames.get(key)
        if existing is not None:
            if existing.domain_state.get("pending_proposal") is not None:
                raise ShopPilotDomainError(
                    ErrorCode.INVALID_STATE, "请先完成当前已保存的写入提案。"
                )
            if (
                stack.active_frame_id == key
                and existing.binding == frame.binding
                and key in prior.get("subtask_slots", {})
            ):
                return
            stack = TaskStack(
                frames={k: v for k, v in stack.frames.items() if k != key},
                active_frame_id=None if stack.active_frame_id == key else stack.active_frame_id,
                frame_stack=tuple(k for k in stack.frame_stack if k != key),
                co_active_frame_ids=tuple(k for k in stack.co_active_frame_ids if k != key),
            )
        stack = push_frame(
            stack,
            frame,
            max_open_frames=self.settings.max_open_task_frames,
            turn_index=incoming["turn_index"],
            now=self.clock(),
            write_epoch=prior.get("session_write_count", 0),
        )
        slot = SubtaskSlot(
            subtask_id=key,
            domain=frame.domain,
            goal=frame.goal,
            status="active",
            order_id=frame.binding.order_id,
            item_id=frame.binding.item_id,
            order_version=frame.binding.order_version,
            domain_state={
                **frame.domain_state,
                "active_binding": frame.binding.model_dump(mode="json"),
            },
        )
        incoming["subtask_slots"] = {key: slot.model_dump(mode="json")}
        incoming["frames"] = cast(TaskMap, stack_payload(stack)["frames"])
        incoming["active_frame_id"] = stack.active_frame_id
        incoming["frame_stack"] = list(stack.frame_stack)
        incoming["co_active_frame_ids"] = list(stack.co_active_frame_ids)

    def resume_from_human(
        self, session_id: str, body: HumanDecideRequest
    ) -> tuple[HumanDecisionAuditDTO, SupervisorState]:
        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        with session_turn_lock(session_id):
            snapshot = self.graph.get_state(config)
            if not snapshot.values.get("handoff_id") or (
                not snapshot.interrupts and body.decision not in ("return_to_ai", "resolve")
            ):
                raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "没有待恢复的人工挂起。")
            with self.sessions() as session:
                audit, update = apply_human_decision(session, snapshot.values, body, self.clock())
                session.commit()
            if snapshot.interrupts:
                self.graph.invoke(Command(resume=update), config, durability="sync")
            else:
                self.graph.update_state(config, update, as_node="handoff_wait")
            return audit, cast(SupervisorState, self.graph.get_state(config).values)

    def _waiting_state(
        self, previous: SupervisorState, request: ChatRequest, admission: BuyerAdmission
    ) -> SupervisorState:
        state = cast(SupervisorState, dict(previous))
        state["session_id"] = request.session_id
        state["user_id"] = request.user_id
        state["reply"] = admission.waiting_reply
        state["ownership_state"] = admission.ownership_state
        state["handoff_id"] = admission.handoff_id
        state["invalid_attachment"] = False
        # This message did not enter the graph, so it must not reuse the suspended trace.
        index = int(state.get("turn_index") or 0) + 1
        state["turn_index"] = index
        state["turn_trace"] = SupervisorTurnTrace(turn_index=index).model_dump(mode="json")
        return state

    def _record_reply(self, request: ChatRequest, reply: str) -> None:
        buyer_text = request.message
        if buyer_text and not InputGuard.inspect_user_input(
            buyer_text, max_chars=self.settings.guardrail_max_input_chars
        ).decision.allowed:
            buyer_text = ""
        if not buyer_text and not reply:
            return
        with _reply_write, self.sessions() as session:
            if buyer_text:
                remember_buyer_message(session, request.session_id, request.user_id, buyer_text)
            elif session.get(SupportSession, request.session_id) is None:
                return
            if reply:
                append_session_message(session, request.session_id, "ai_agent", "ai", reply)
            session.commit()

    def _prepare_handoff(self, state: SupervisorState) -> SupervisorState:
        # Handoff interrupts before aggregation. Preserve this turn's completed worker evidence.
        outputs = (SubtaskOutput.model_validate(raw) for raw in state["subtask_outputs"].values())
        raw_plan = state.get("turn_plan")
        plan = TaskDispatchPlan.model_validate(raw_plan) if raw_plan else None
        trace = _completed_trace(state, outputs, plan).model_dump(mode="json")
        with self.sessions() as session:
            update = run_prepare_handoff(session, self.settings, self.models, state, self.clock())
            update["turn_trace"] = trace
            session.commit()
        return cast(SupervisorState, update)

    def _handoff_wait(self, state: SupervisorState) -> SupervisorState:
        # Resume restarts this node. Interrupt before any session, model or quote work.
        resumed = cast(object, interrupt({"handoff_id": state.get("handoff_id")}))
        if not isinstance(resumed, dict):
            raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "人工裁决缺失。")
        return cast(SupervisorState, resumed)

    def _validated_attachments(self, request: ChatRequest) -> list[Wire]:
        if (
            not request.attachments
            or not InputGuard.inspect_user_input(
                request.message, max_chars=self.settings.guardrail_max_input_chars
            ).decision.allowed
        ):
            return []
        return [
            validate_image(image, self.settings.vision_max_image_bytes).model_dump(mode="json")
            for image in request.attachments
        ]

    def _import_turn(self, config: RunnableConfig, legacy: LegacyTurn) -> None:
        state = legacy.state
        slot = save_after_sales_slot(
            SubtaskSlot(
                subtask_id="after_sales",
                domain="after_sales",
                goal="续办原售后事项",
                status=legacy.status,
            ),
            state,
            legacy.status,
        )
        spec = SubtaskSpec(subtask_id=slot.subtask_id, domain="after_sales", goal=slot.goal)
        plan = TaskDispatchPlan(action="dispatch", subtasks=(spec,))
        history = list(state.get("messages", []))
        if (
            legacy.unfinished
            and history
            and history[-1]["role"] == "user"
            and history[-1]["content"] == state["user_message"]
        ):
            history.pop()
        initial = SupervisorState(
            user_id=state["user_id"],
            session_id=state["session_id"],
            turn_index=state["turn_index"],
            user_message=state["user_message"],
            messages=history,
            session_write_count=legacy.quota,
            attachments=[],
            visual_evidences=[],
            subtask_outputs={},
            subtask_slots={slot.subtask_id: slot.model_dump(mode="json")},
            active_subtask_ids=[slot.subtask_id],
            turn_plan=plan.model_dump(mode="json"),
            worker_calls={},
            remaining=[],
            batch=[],
            notice="",
            invalid_attachment=False,
            reply=state.get("reply", ""),
            injection_risk=state.get("injection_risk", "none"),
            output_strict_mode=state.get("output_strict_mode", False),
            turn_trace=SupervisorTurnTrace(turn_index=state["turn_index"]).model_dump(mode="json"),
        )
        self.graph.update_state(
            config, initial, as_node="collect" if legacy.unfinished else "aggregate"
        )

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
        admitted = SupervisorState(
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
            resume_prompt="",
            disambiguation=None,
            turn_trace=SupervisorTurnTrace(
                turn_index=state["turn_index"], guardrail_events=(gate.decision,)
            ).model_dump(mode="json"),
        )
        pending = state.get("pending_service_tasks")
        if pending:
            admitted["pending_service_tasks"] = pending
        return admitted

    @staticmethod
    def _after_admission(state: SupervisorState) -> str:
        if state["notice"]:
            return "aggregate"
        if state.get("handoff_request") and not state.get("handoff_prepared"):
            return "prepare_handoff"
        return "planner"

    def _plan(self, state: SupervisorState) -> SupervisorState:
        slots = state.get("subtask_slots", {})
        try:
            reply = (
                self.models("planner")
                .bind_tools(())
                .invoke(
                    _planner_messages(self._loaded_stack(state), state),
                    response_schema=TaskDispatchPlan,
                )
            )
            plan = _redirect_entry(state, reply.parse_structured(TaskDispatchPlan))
            if any(k not in slots or not _available(slots[k]) for k in plan.abandoned_subtask_ids):
                raise ValueError("Only an open task may be abandoned.")
            for spec in plan.subtasks:
                slot = slots.get(spec.subtask_id)
                terminal_case = (
                    slot
                    and spec.domain == "after_sales"
                    and SubtaskSlot.model_validate(slot).domain_state.get("fsm_state")
                    in ("SETTLED", "ESCALATED")
                )
                if slot and (
                    slot["domain"] != spec.domain or not (_available(slot) or terminal_case)
                ):
                    raise ValueError("Task identity cannot be rebound.")
        except TimeoutError as exc:
            raise ShopPilotDomainError(ErrorCode.LLM_UNAVAILABLE, "规划模型暂时不可用。") from exc
        except ValueError:
            plan = TaskDispatchPlan(
                action="clarify", clarification_question="请说明您想继续办理哪一项业务。"
            )
        return self._arranged(state, plan)

    def _loaded_stack(self, state: SupervisorState) -> TaskStack:
        return load_stack(
            state.get("frames"),
            active_frame_id=state.get("active_frame_id"),
            frame_stack=state.get("frame_stack"),
            co_active_frame_ids=state.get("co_active_frame_ids"),
            slots=state.get("subtask_slots", {}),
            now=self.clock(),
            turn_index=state["turn_index"],
            write_epoch=state.get("session_write_count", 0),
            max_open_frames=self.settings.max_open_task_frames,
        )

    def _arranged(self, state: SupervisorState, plan: TaskDispatchPlan) -> SupervisorState:
        clarify = TaskDispatchPlan(
            action="clarify", clarification_question="请说明您想继续办理哪一项业务。"
        )
        with self.sessions() as session:
            try:
                arranged = self._place(state, plan, session)
            except ValueError:
                plan = clarify
                arranged = self._place(state, plan, session)
        # End the lookup snapshot before writing counters after an independent ownership audit.
        with self.sessions() as session:
            trigger = note_planning_outcome(
                session,
                self.settings,
                session_id=state["session_id"],
                user_id=state["user_id"],
                clarified=plan.action == "clarify",
                progressed=bool(plan.subtasks),
            )
            session.commit()
        result = SupervisorState(
            turn_plan=plan.model_dump(mode="json"),
            subtask_slots=cast(TaskMap, arranged.slots),
            subtask_outputs=cast(TaskMap, arranged.outputs),
            notice=arranged.notice or plan.clarification_question or "",
            remaining=arranged.remaining,
            frames=cast(TaskMap, stack_payload(arranged.stack)["frames"]),
            active_frame_id=arranged.stack.active_frame_id,
            frame_stack=list(arranged.stack.frame_stack),
            co_active_frame_ids=list(arranged.stack.co_active_frame_ids),
            output_strict_mode=state["output_strict_mode"] or arranged.strict,
            disambiguation=arranged.disambiguation,
            resume_prompt=arranged.notice,
        )
        if trigger is not None:
            result["handoff_request"] = trigger.model_dump(mode="json")
        return result

    def _place(
        self, state: SupervisorState, plan: TaskDispatchPlan, session: Session
    ) -> Arrangement:
        return arrange_turn(
            plan,
            state.get("subtask_slots", {}),
            self._loaded_stack(state),
            message=state["user_message"],
            user_id=state["user_id"],
            session_id=state["session_id"],
            turn_index=state["turn_index"],
            write_epoch=state.get("session_write_count", 0),
            write_events=read_events(state.get("write_events")),
            now=self.clock(),
            settings=self.settings,
            session=session,
            policy=self.policy,
            entry=_entry_model(state),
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
        context = ToolContext(
            session,
            actor_user_id=buyer,
            now=self.clock(),
            policy=self.policy,
            support_session_id=thread,
        )
        names = DOMAIN_ALLOWED_TOOLS[slot.domain]
        if slot.domain_state.get("pending_proposal"):
            guard = ToolGuardContext.from_slot(
                slot,
                session_id=thread,
                actor_user_id=buyer,
                allowed_tools=names,
                session_write_count=quota,
                injection_risk=risk,
            ).framed()
        else:
            guard = ToolGuardContext(
                slot=slot,
                session_id=thread,
                actor_user_id=buyer,
                allowed_tools=names,
                session_write_count=quota,
                injection_risk=risk,
                fsm_state="INIT",
            ).framed()
        return DomainToolRunner(
            context, guard, self.settings, budget=self.settings.max_tool_steps_per_turn
        )

    def _single_after_sales(self, state: SupervisorState) -> SupervisorState:
        (spec,) = TaskDispatchPlan.model_validate(state["turn_plan"]).subtasks
        slot = SubtaskSlot.model_validate(state["subtask_slots"][spec.subtask_id])
        with self.sessions() as session:
            tools = self._tools(
                session,
                slot,
                state["user_id"],
                state["session_id"],
                state["session_write_count"],
                state["injection_risk"],
            )
            try:
                context = SpecialistContext(
                    spec,
                    state["user_message"],
                    tuple(VisualEvidence.model_validate(i) for i in state["visual_evidences"]),
                    tools,
                    DeferredChatModel(lambda: self.models((spec.domain, spec.subtask_id))),
                    state["turn_index"],
                )
                result = AfterSalesAgent().advance_step(context)
            except TimeoutError as exc:
                raise ShopPilotDomainError(
                    ErrorCode.LLM_UNAVAILABLE, "售后模型暂时不可用。"
                ) from exc
        if isinstance(result, SubtaskSlot):
            kept = _retain_slot(slot, result)
            update = SupervisorState(subtask_slots={slot.subtask_id: kept.model_dump(mode="json")})
        else:
            update = _publish(_retain_binding(slot, result))
        update["remaining"] = []
        return update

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
        update = _publish(_retain_binding(slot, result))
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
        receipt = result.output.mutation_receipt if result.output else None
        if receipt is not None and receipt.ok:
            # Even a replay is the first settlement in this parent checkpoint lineage.
            count = state["session_write_count"] + 1
            update["session_write_count"] = count
            if slot.order_id is not None:
                events: list[list[int | str]] = [
                    [epoch, order_id] for epoch, order_id in read_events(state.get("write_events"))
                ]
                recorded: list[int | str] = [count, slot.order_id]
                if recorded not in events:
                    events.append(recorded)
                update["write_events"] = events
        return update

    def _aggregate(self, state: SupervisorState) -> SupervisorState:
        raw_plan = state["turn_plan"]
        plan = TaskDispatchPlan.model_validate(raw_plan) if raw_plan else None
        ids = (
            [s.subtask_id for s in plan.subtasks] + list(plan.abandoned_subtask_ids) if plan else []
        )
        stack, prompt = absorb_completed(self._loaded_stack(state), state.get("subtask_slots", {}))
        notice, closing = _split_resume(state["notice"], prompt)
        outputs = [SubtaskOutput.model_validate(state["subtask_outputs"][key]) for key in ids]
        strict = state["output_strict_mode"] or any(
            o.structured_facts.get("injection_risk") in ("medium", "high")
            or o.structured_facts.get("strict_mode")
            for o in outputs
        )
        with self.sessions() as session:
            reply, decisions, sections = self.aggregator.render(
                outputs,
                notice=notice,
                closing=closing,
                strict=strict,
                templates_only=get_runtime(ExecutionContext).context["recovering_write"]
                or plan is None,
                session=session,
                session_id=state["session_id"],
            )
        stack = _restore_unshown_reconfirm(stack, outputs, sections)
        final = _completed_trace(state, outputs, plan, decisions)
        history = list(state.get("messages", []))
        if state["user_message"]:
            history.append({"role": "user", "content": state["user_message"]})
        history.append({"role": "assistant", "content": reply})
        return SupervisorState(
            reply=reply,
            published_subtasks={
                o.subtask_id: _public_output(
                    o,
                    sections[o.subtask_id],
                    SubtaskSlot.model_validate(state["subtask_slots"][o.subtask_id]),
                )
                for o in outputs
            },
            turn_trace=final.model_dump(mode="json"),
            messages=history,
            worker_calls={},
            output_strict_mode=strict,
            active_subtask_ids=active_ids(stack),
            frames=cast(TaskMap, stack_payload(stack)["frames"]),
            active_frame_id=stack.active_frame_id,
            frame_stack=list(stack.frame_stack),
            co_active_frame_ids=list(stack.co_active_frame_ids),
            resume_prompt=closing,
        )
