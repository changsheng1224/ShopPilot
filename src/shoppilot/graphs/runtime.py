"""Project the Supervisor's completed turn onto the public chat contract."""

from collections.abc import Callable
from datetime import UTC, datetime

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import TypeAdapter
from sqlalchemy.orm import Session

from shoppilot.agents.aggregator import ModelFor
from shoppilot.agents.supervisor import Supervisor, SupervisorState
from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.fsm import ChatRequest, ChatResponse, FsmState, FsmTurnTrace
from shoppilot.contracts.multi_agent import SubtaskOutput, SubtaskSlot, SupervisorTurnTrace
from shoppilot.graphs.state import AfterSalesState
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.llm import ChatModelProtocol
from shoppilot.multimodal import VisionEvidenceParserProtocol, create_vision_evidence_parser


def utc_now() -> datetime:
    return datetime.now(UTC)


def _display_state(slots: list[SubtaskSlot], trace: SupervisorTurnTrace) -> FsmState:
    if any(s.status == "awaiting_user" and s.domain_state.get("order_card") for s in slots):
        return "AWAITING_USER_CONFIRM"
    if any(s.status == "escalated" for s in slots):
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
    current = [item.subtask_id for item in supervisor_trace.subtasks]
    slots = [SubtaskSlot.model_validate(s) for s in state.get("subtask_slots", {}).values()]
    by_id = {s.subtask_id: s for s in slots}
    visible = [by_id[key] for key in current] + [
        s
        for s in slots
        if s.subtask_id not in current and s.status in ("active", "awaiting_user", "escalated")
    ]
    published = state.get("published_subtasks", {})
    outputs = tuple(
        SubtaskOutput.model_validate(published[s.subtask_id])
        for s in visible
        if s.subtask_id in published
    )
    case = next(
        (s for s in visible if s.domain == "after_sales" and s.domain_state.get("fsm_state")), None
    )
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
    )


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
    ) -> None:
        self.supervisor = Supervisor(
            session_factory,
            checkpointer,
            chat_model if callable(chat_model) else lambda _: chat_model,
            settings,
            clock=clock,
            policy=policy,
            vision_parser=vision_parser or create_vision_evidence_parser(settings),
        )

    def chat(self, request: ChatRequest, *, debug_fsm: bool = False) -> ChatResponse:
        return project_chat(self.supervisor.turn(request), debug_fsm)
