"""Local workbench routes. Only finished, guard-reviewed replies enter the event stream."""

from collections.abc import Iterator
from contextlib import nullcontext
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter
from sqlalchemy.orm import Session

from shoppilot.agents.supervisor import SupervisorState
from shoppilot.api.demo import DemoRouting, presets
from shoppilot.api.routes.agent_desk import latest_package
from shoppilot.api.routes.debug import resettable_settings
from shoppilot.config import Settings
from shoppilot.contracts.common import ApiErrorResponse, ReadModel
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatResponse, FsmTurnTrace
from shoppilot.contracts.handoff import HandoffPackage
from shoppilot.contracts.multi_agent import SubtaskSlot
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.tool_scope import DOMAIN_ALLOWED_TOOLS
from shoppilot.contracts.workbench import (
    CheckoutDraftEvent,
    DbDiffSnapshotEvent,
    DemoPresetId,
    DemoPresetInfo,
    DemoResetResponse,
    FsmTransitionEvent,
    GuardrailDecisionEvent,
    HandoffTriggeredEvent,
    PresentedEvidence,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamRequest,
    TaskStackUpdateEvent,
    TokenChunkEvent,
    ToolCallResultEvent,
)
from shoppilot.db.seeder import reset_and_load_seed
from shoppilot.db.session import get_db_session
from shoppilot.db.snapshot import Snapshot, diff_db_snapshots, export_db_snapshot
from shoppilot.eval.scenarios import load_offline_script
from shoppilot.graphs.runtime import ChatService
from shoppilot.graphs.state import AfterSalesState
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.tools import list_tools

router = APIRouter(
    dependencies=[Depends(resettable_settings)], responses={403: {"model": ApiErrorResponse}}
)
Db = Annotated[Session, Depends(get_db_session)]


@router.get("/api/demo/presets")
def list_presets() -> tuple[DemoPresetInfo, ...]:
    return tuple(info for _, info in presets().values())


@router.post("/api/demo/reset")
def reset(preset: DemoPresetId, request: Request, session: Db) -> DemoResetResponse:
    case, info = presets()[preset]
    settings: Settings = request.app.state.settings
    demo: DemoRouting | None = request.app.state.demo_routes
    key = uuid4().hex
    script = load_offline_script(case.scenario_id, scenario=case) if demo else None
    with request.app.state.workbench_lock, demo.lock if demo else nullcontext():
        result = reset_and_load_seed(session, case.initial_db_seed, settings)
        request.app.state.scenario_now = result.anchor_time
        if demo and script:
            demo.reset(key, info.buyer_user_id, script)
        return DemoResetResponse(
            preset=info,
            session_id=key,
            anchor_time=result.anchor_time,
            offline_script_active=script is not None,
            snapshot=export_db_snapshot(session),
        )


def _transition(reply: ChatResponse, state: SupervisorState) -> FsmTransitionEvent:
    trace = reply.supervisor_trace
    assert trace is not None
    allowed: set[str] = set()
    start = None
    for task in trace.subtasks:
        if task.domain != "after_sales":
            allowed.update(DOMAIN_ALLOWED_TOOLS[task.domain])
            continue
        slot = SubtaskSlot.model_validate(state["subtask_slots"][task.subtask_id])
        fsm = TypeAdapter(AfterSalesState).validate_python(slot.domain_state)
        if end := fsm.get("fsm_state"):
            allowed.update(StateToolBinder.allowed_tool_names(end, fsm.get("intent")))
        if raw := fsm.get("turn_trace"):
            turn = FsmTurnTrace.model_validate(raw)
            if turn.turn_index == trace.turn_index and (
                start is None or task.subtask_id == reply.active_frame_id
            ):
                start = turn.start_state
    return FsmTransitionEvent(
        active_domains=tuple(dict.fromkeys(task.domain for task in trace.subtasks)),
        start_state=start,
        end_state=reply.fsm_state,
        allowed_tools=tuple(sorted(allowed)),
        blocked_tools=tuple(sorted({t.name for t in list_tools()} - allowed)),
        bound_order_id=reply.bound_order_id,
        bound_item_id=reply.bound_item_id,
    )


def _frame(event: str, data: ReadModel) -> str:
    return f"event: {event}\ndata: {data.model_dump_json()}\n\n"


def _frames(
    body: StreamRequest,
    reply: ChatResponse,
    state: SupervisorState,
    before: Snapshot,
    after: Snapshot,
    package: HandoffPackage | None,
    simulated: bool,
) -> Iterator[str]:
    trace = reply.supervisor_trace
    assert trace is not None
    yield _frame("fsm_transition", _transition(reply, state))
    hints = {a.attachment_id: a.kind_hint for a in body.attachments}
    evidence = (VisualEvidence.model_validate(e) for e in state.get("visual_evidences", []))
    yield _frame(
        "task_stack_update",
        TaskStackUpdateEvent(
            active_frame_id=reply.active_frame_id,
            task_stack=reply.task_stack or (),
            disambiguation=reply.disambiguation,
            pending_service_tasks=reply.pending_service_tasks or (),
            visual_evidence=tuple(
                PresentedEvidence(kind_hint=hints[e.attachment_id], simulated=simulated, evidence=e)
                for e in evidence
                if e.attachment_id in hints
            ),
        ),
    )
    for task in trace.subtasks:
        for i, result in enumerate(task.calls):
            yield _frame(
                "tool_call_result",
                ToolCallResultEvent(
                    subtask_id=task.subtask_id,
                    domain=task.domain,
                    stage="prepare" if i in task.prepare_call_indices else "execute",
                    result=result,
                ),
            )
    for decision in trace.guardrail_events:
        yield _frame("guardrail_decision", GuardrailDecisionEvent(decision=decision))
    yield _frame(
        "db_diff_snapshot",
        DbDiffSnapshotEvent(diff=diff_db_snapshots(before, after), snapshot=after),
    )
    if package and reply.ownership_state:
        yield _frame(
            "handoff_triggered",
            HandoffTriggeredEvent(
                handoff_id=package.handoff_id,
                ownership_state=reply.ownership_state,
                reason_code=package.reason_code,
                handoff=package,
            ),
        )
    for draft in reply.checkout_drafts or ():
        yield _frame("checkout_draft", CheckoutDraftEvent(draft=draft))
    for offset in range(0, len(reply.reply), 24):
        yield _frame("token", TokenChunkEvent(text=reply.reply[offset : offset + 24]))
    yield _frame(
        "done",
        StreamDoneEvent(
            session_id=reply.session_id, ownership_state=reply.ownership_state or "AI_ACTIVE"
        ),
    )


@router.post(
    "/api/chat/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
def chat_stream(body: StreamRequest, request: Request, session: Db) -> StreamingResponse:
    service: ChatService = request.app.state.chat_service
    demo: DemoRouting | None = request.app.state.demo_routes
    chat = body.chat_request()
    states: list[SupervisorState] = []
    try:
        with request.app.state.workbench_lock, demo.turn(chat) if demo else nullcontext():
            before = export_db_snapshot(session)
            old_package = latest_package(session, body.session_id)
            old_id = old_package.handoff_id if old_package else None
            session.rollback()  # The supervisor writes using its own sessions.
            simulated = bool(demo and demo.current.get() and request.app.state.simulated_vision)
            if not simulated and any(a.kind_hint == "order_screenshot" for a in body.attachments):
                raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "此上传类型仅用于离线演示。")
            reply = service.chat(chat, debug_fsm=True, observe=states.append)
            after = export_db_snapshot(session)
            record = (
                latest_package(session, body.session_id)
                if reply.handoff_id and reply.handoff_id != old_id
                else None
            )
            package = HandoffPackage.model_validate(record.package_json) if record else None
            events = tuple(_frames(body, reply, states[0], before, after, package, simulated))
    except ShopPilotDomainError as exc:
        events = (
            _frame(
                "error", StreamErrorEvent(error_code=exc.error_code, message="本轮请求未能完成。")
            ),
        )
    return StreamingResponse(
        iter(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
