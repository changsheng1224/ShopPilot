"""Project the Supervisor's completed turn onto the public chat contract."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import cast

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import TypeAdapter
from sqlalchemy.orm import Session

from shoppilot.agents.aggregator import ModelFor
from shoppilot.agents.supervisor import Supervisor, SupervisorState
from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.events import ServiceTaskDTO
from shoppilot.contracts.fsm import ChatRequest, ChatResponse, FsmState, FsmTurnTrace
from shoppilot.contracts.handoff import (
    HumanDecideRequest,
    HumanDecisionAuditDTO,
    OwnershipState,
    SessionOwnershipDTO,
)
from shoppilot.contracts.multi_agent import SubtaskOutput, SubtaskSlot, SupervisorTurnTrace
from shoppilot.contracts.task_stack import DisambiguationCard, TaskFrameSummary
from shoppilot.graphs.state import AfterSalesState
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.llm import ChatModelProtocol
from shoppilot.multimodal import VisionEvidenceParserProtocol, create_vision_evidence_parser
from shoppilot.state.task_stack import TaskStack


def utc_now() -> datetime:
    return datetime.now(UTC)


def _display_state(slots: list[SubtaskSlot], trace: SupervisorTurnTrace) -> FsmState:
    if any(s.status == "awaiting_user" and s.domain_state.get("order_card") for s in slots):
        return "AWAITING_USER_CONFIRM"
    opened = [slot for slot in slots if slot.status in ("active", "awaiting_user")]
    if any(slot.status == "escalated" for slot in slots) and not opened:
        return "ESCALATED"
    if (
        trace.plan is None
        or trace.plan.action == "clarify"
        or any(s.status in ("active", "awaiting_user") for s in slots)
    ):
        return "INIT"
    return "SETTLED" if any(s.status == "completed" for s in slots) else "INIT"


def project_chat(state: SupervisorState, debug: bool) -> ChatResponse:
    supervisor_trace = SupervisorTurnTrace.model_validate(state["turn_trace"])
    current = (
        []
        if state.get("handoff_prepared")
        else [item.subtask_id for item in supervisor_trace.subtasks]
    )
    slots = [SubtaskSlot.model_validate(s) for s in state.get("subtask_slots", {}).values()]
    by_id = {s.subtask_id: s for s in slots}
    stack = _task_stack(state)
    suspended = _suspended_ids(stack)
    visible = [by_id[key] for key in current if key not in suspended] + [
        s
        for s in slots
        if s.subtask_id not in current
        and s.subtask_id not in suspended
        and s.status in ("active", "awaiting_user", "escalated")
    ]
    published = state.get("published_subtasks", {})
    outputs = tuple(
        SubtaskOutput.model_validate(published[s.subtask_id])
        for s in visible
        if s.subtask_id in published
    )
    case = _active_case(visible, stack)
    fsm = (
        TypeAdapter(AfterSalesState).validate_python(case.domain_state)
        if case
        else AfterSalesState()
    )
    fsm_state = fsm.get("fsm_state") or _display_state(visible, supervisor_trace)
    raw_trace = fsm.get("turn_trace")
    trace = (
        FsmTurnTrace.model_validate(raw_trace)
        if debug and raw_trace and raw_trace.get("turn_index") == state["turn_index"]
        else None
    )
    receipt = fsm.get("mutation_receipt")
    return ChatResponse(
        session_id=state["session_id"],
        reply=state["reply"],
        fsm_state=fsm_state,
        allowed_tools=StateToolBinder.allowed_tool_names(fsm_state, fsm.get("intent"))
        if case
        else (),
        bound_order_id=fsm.get("bound_order_id"),
        bound_item_id=fsm.get("bound_item_id"),
        entity_id=MutationResult.model_validate(receipt).entity_id if receipt else None,
        trace=trace,
        supervisor_trace=supervisor_trace if debug else None,
        subtasks=outputs or None,
        checkout_drafts=tuple(o.checkout_draft for o in outputs if o.checkout_draft) or None,
        dispute_bundle=next((o.dispute_bundle for o in outputs if o.dispute_bundle), None),
        active_frame_id=stack.active_frame_id if stack else None,
        task_stack=_open_summaries(stack),
        disambiguation=_public_card(state),
        ownership_state=_ownership(state),
        handoff_id=_handoff_id(state),
        pending_service_tasks=_pending_tasks(state),
    )


def _ownership(state: SupervisorState) -> OwnershipState | None:
    value = state.get("ownership_state")
    if value in {"AI_ACTIVE", "PENDING_HANDOFF", "HUMAN_OWNED", "RESOLVED"}:
        return cast(OwnershipState, value)
    return None


def _pending_tasks(state: SupervisorState) -> tuple[ServiceTaskDTO, ...] | None:
    raw = state.get("pending_service_tasks")
    if not isinstance(raw, list) or not raw:
        return None
    return tuple(ServiceTaskDTO.model_validate(item) for item in raw)


def _handoff_id(state: SupervisorState) -> str | None:
    value = state.get("handoff_id")
    return value if isinstance(value, str) and value else None


def _case(slot: SubtaskSlot) -> bool:
    return slot.domain == "after_sales" and bool(slot.domain_state.get("fsm_state"))


def _active_case(slots: list[SubtaskSlot], stack: TaskStack | None) -> SubtaskSlot | None:
    """The open frame owns the public state. A closed escalation does not replace it."""
    active = stack.active_frame_id if stack is not None else None
    preferred = [slot for slot in slots if slot.subtask_id == active]
    others = [slot for slot in slots if slot.subtask_id != active and slot.status != "escalated"]
    chosen = next((slot for slot in (*preferred, *others) if _case(slot)), None)
    if chosen is not None or any(slot.status in ("active", "awaiting_user") for slot in slots):
        return chosen
    return next((slot for slot in slots if slot.status == "escalated" and _case(slot)), None)


def _suspended_ids(stack: TaskStack | None) -> set[str]:
    if stack is None:
        return set()
    return {key for key, frame in stack.frames.items() if frame.status == "suspended"}


def _task_stack(state: SupervisorState) -> TaskStack | None:
    frames = state.get("frames")
    if not frames:
        return None
    return TaskStack.model_validate(
        {
            "frames": frames,
            "active_frame_id": state.get("active_frame_id"),
            "frame_stack": state.get("frame_stack") or [],
            "co_active_frame_ids": state.get("co_active_frame_ids") or [],
        }
    )


def _open_summaries(stack: TaskStack | None) -> tuple[TaskFrameSummary, ...] | None:
    if stack is None:
        return None
    order = (*stack.frame_stack, *stack.co_active_frame_ids)
    if not order:
        return None
    return tuple(TaskFrameSummary.from_frame(stack.frames[key]) for key in order)


def _public_card(state: SupervisorState) -> DisambiguationCard | None:
    raw = state.get("disambiguation")
    return DisambiguationCard.model_validate(raw) if raw else None


class ChatService:
    def __init__(
        self,
        session_factory: Callable[[], Session],
        checkpointer: SqliteSaver,
        chat_model: ChatModelProtocol | ModelFor,
        settings: Settings,
        *,
        policy: PolicyConfig | None = None,
        clock: Callable[[], datetime] = utc_now,
        vision_parser: VisionEvidenceParserProtocol | None = None,
        reviewer_model: ChatModelProtocol | None = None,
    ) -> None:
        self.supervisor = Supervisor(
            session_factory,
            checkpointer,
            chat_model if callable(chat_model) else lambda _: chat_model,
            settings,
            clock=clock,
            policy=policy,
            reviewer_model=reviewer_model,
            vision_parser=vision_parser or create_vision_evidence_parser(settings),
        )

    def chat(
        self,
        request: ChatRequest,
        *,
        debug_fsm: bool = False,
        observe: Callable[[SupervisorState], None] | None = None,
    ) -> ChatResponse:
        state = self.supervisor.turn(request)
        response = project_chat(state, debug_fsm)
        if observe is not None:
            observe(state)
        return response

    def resume_from_human(
        self, session_id: str, body: HumanDecideRequest
    ) -> tuple[HumanDecisionAuditDTO, ChatResponse]:
        audit, state = self.supervisor.resume_from_human(session_id, body)
        return audit, project_chat(state, False)

    def close_session(self, session_id: str, user_id: str) -> SessionOwnershipDTO:
        return self.supervisor.close_buyer_session(session_id, user_id)
