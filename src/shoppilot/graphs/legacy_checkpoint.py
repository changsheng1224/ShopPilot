"""Read the old single-FSM checkpoint once, retaining the original buyer and write identity."""

from dataclasses import dataclass
from typing import get_args

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import TypeAdapter

from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import FsmState, FsmTurnTrace
from shoppilot.contracts.multi_agent import SubtaskStatus
from shoppilot.graphs.state import AfterSalesState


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
