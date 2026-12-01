"""Read the old single-FSM checkpoint once, retaining the original buyer and write identity."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import get_args

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import TypeAdapter

from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import FsmState, FsmTurnTrace
from shoppilot.contracts.multi_agent import SubtaskSlot, SubtaskStatus
from shoppilot.contracts.task_stack import EntityBinding, TaskFrame, TaskFrameStatus
from shoppilot.graphs.state import AfterSalesState
from shoppilot.state.task_stack import TaskStack, push_frame


@dataclass(frozen=True)
class LegacyTurn:
    state: AfterSalesState
    status: SubtaskStatus
    quota: int
    unfinished: bool


def read_legacy_turn(
    saver: SqliteSaver, config: RunnableConfig, buyer: str, thread: str
) -> LegacyTurn | None:
    saved = saver.get_tuple(config)
    if saved is None:
        return None
    channels = saved.checkpoint["channel_values"]
    queued = [name for name in get_args(FsmState.__value__) if f"branch:to:{name}" in channels]
    first_input = channels.get("__start__", {})
    first = bool(first_input) and "user_id" not in first_input and "turn_index" in first_input
    if "turn_plan" in channels or not (queued or first or "fsm_state" in channels):
        return None
    owner = channels.get("user_id") or saved.metadata.get("initial_buyer")
    if owner != buyer or channels.get("session_id", thread) != thread:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
    state = TypeAdapter(AfterSalesState).validate_python(
        {**channels, **(first_input if first else {})}, strict=True
    )
    state.update(
        AfterSalesState(user_id=buyer, session_id=thread, specialist_subtask_id="after_sales")
    )
    state.setdefault("fsm_state", "INIT")
    unfinished = first or bool(queued)
    status: SubtaskStatus = "awaiting_user"
    if unfinished:
        # A newly queued turn can still carry the previous reply.
        state["reply"] = ""
        status = "active"
    elif state["fsm_state"] == "ESCALATED":
        status = "escalated"
    elif state["fsm_state"] == "SETTLED":
        status = "completed"
    elif raw_trace := state.get("turn_trace"):
        event = FsmTurnTrace.model_validate(raw_trace).nodes[-1].event
        if event == "cancel":
            status = "abandoned"
        elif event == "deny":
            status = "completed"
    return LegacyTurn(state, status, state.get("session_write_count", 0), unfinished)


def _frame_status(status: SubtaskStatus) -> TaskFrameStatus:
    if status in ("active", "awaiting_user"):
        return "active"
    if status == "abandoned":
        return "cancelled"
    if status == "escalated":
        return "escalated"
    if status == "error":
        return "error"
    return "completed"


def upgrade_slot_checkpoint(
    slots: Mapping[str, object],
    *,
    now: datetime,
    turn_index: int,
    write_epoch: int,
    max_open_frames: int,
) -> TaskStack:
    """Turn a V05 slot checkpoint into frames. The saved write quota is left untouched."""
    stack = TaskStack()
    writers: list[TaskFrame] = []
    readers: list[TaskFrame] = []
    closed: list[TaskFrame] = []
    for raw in slots.values():
        slot = SubtaskSlot.model_validate(raw)
        frame = _frame_from_slot(slot)
        if slot.status in ("active", "awaiting_user") and slot.domain == "sales":
            readers.append(frame)
        elif slot.status in ("active", "awaiting_user"):
            writers.append(frame)
        else:
            closed.append(frame)
    for frame in (*writers, *readers):
        stack = push_frame(
            stack,
            frame,
            max_open_frames=max_open_frames,
            turn_index=turn_index,
            now=now,
            write_epoch=write_epoch,
            co_active=frame.domain == "sales" and stack.active_frame_id is not None,
        )
    if not closed:
        return stack
    frames = dict(stack.frames)
    frames.update({frame.frame_id: frame for frame in closed})
    return stack.model_copy(update={"frames": frames})


def _frame_from_slot(slot: SubtaskSlot) -> TaskFrame:
    return TaskFrame(
        frame_id=slot.subtask_id,
        domain=slot.domain,
        goal=slot.goal,
        status=_frame_status(slot.status),
        binding=EntityBinding(
            order_id=slot.order_id,
            item_id=slot.item_id,
            sku_id=slot.sku_id,
            shop_id=slot.shop_id,
            order_version=slot.order_version,
            binding_source="explicit_id" if slot.order_id else None,
        ),
        domain_state=dict(slot.domain_state),
    )
