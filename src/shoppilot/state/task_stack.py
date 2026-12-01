"""Checkpointable task stack transitions and read-only validation of suspended work."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal, Self

from pydantic import Field, TypeAdapter, field_validator, model_validator
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import RefundQuote
from shoppilot.contracts.task_stack import TaskFrame, TaskFrameSummary
from shoppilot.graphs.state import AfterSalesState, eligibility_recheck
from shoppilot.pricing.refund import QuoteValidityError, verify_refund_quote
from shoppilot.services.queries_orders import get_order_detail

type RecheckReason = Literal[
    "order_version_changed", "refund_quote_expired", "refund_quote_changed"
]
type InvalidationReason = Literal["order_not_editable", "order_version_changed"]


class TaskStack(ReadModel):
    active_frame_id: Identifier | None = None
    frame_stack: tuple[Identifier, ...] = ()
    co_active_frame_ids: tuple[Identifier, ...] = ()
    frames: dict[Identifier, TaskFrame] = Field(default_factory=dict)

    @field_validator("frames")
    @classmethod
    def isolate_frame_state(cls, frames: dict[str, TaskFrame]) -> dict[str, TaskFrame]:
        # Frozen frames contain mutable domain checkpoints owned by this stack snapshot.
        return {key: frame.model_copy(deep=True) for key, frame in frames.items()}

    @model_validator(mode="after")
    def check_topology(self) -> Self:
        ids = (*self.frame_stack, *self.co_active_frame_ids)
        open_ids = {
            key for key, frame in self.frames.items() if frame.status in ("active", "suspended")
        }
        if set(ids) != open_ids or len(set(ids)) != len(ids):
            raise ValueError("Every open frame must have exactly one stack position.")
        if any(key != frame.frame_id for key, frame in self.frames.items()):
            raise ValueError("Frame keys must match their IDs.")
        if self.active_frame_id is not None and self.frame_stack[-1:] != (self.active_frame_id,):
            raise ValueError("The active frame must be at the top of the main stack.")
        for key in self.frame_stack:
            frame = self.frames[key]
            if key == self.active_frame_id:
                if frame.status != "active":
                    raise ValueError("The primary frame must be active.")
            elif (
                frame.status != "suspended"
                or frame.suspended_at is None
                or frame.suspended_at_turn is None
                or frame.write_epoch_at_suspend is None
                or frame.domain_state.get("pending_proposal") is not None
            ):
                raise ValueError(
                    "Suspended frames require a suspension point and no pending write."
                )
        for key in self.co_active_frame_ids:
            frame = self.frames[key]
            if frame.domain != "sales" or frame.status != "active":
                raise ValueError(
                    "Only active read-only shopping frames may run alongside the primary."
                )
        return self


class CloseOutcome(ReadModel):
    stack: TaskStack
    resume_prompt: TaskFrameSummary | None = None


class ResumeOutcome(ReadModel):
    stack: TaskStack
    recheck_reason: RecheckReason | None = None
    invalidated_reason: InvalidationReason | None = None


def _reject_pending(frame: TaskFrame) -> None:
    if frame.domain_state.get("pending_proposal") is not None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "请先完成当前已保存的写入提案。")


def _suspend_current(
    stack: TaskStack, *, now: datetime, turn_index: int, write_epoch: int
) -> dict[str, TaskFrame]:
    frames = dict(stack.frames)
    if stack.active_frame_id is not None:
        frame = frames[stack.active_frame_id]
        _reject_pending(frame)
        if turn_index < 1 or write_epoch < 0:
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "挂起位置无效。")
        frames[frame.frame_id] = frame.model_copy(
            update={
                "status": "suspended",
                "suspended_at_turn": turn_index,
                "suspended_at": now,
                "write_epoch_at_suspend": write_epoch,
            }
        )
    return frames


def push_frame(
    stack: TaskStack,
    new_frame: TaskFrame,
    *,
    max_open_frames: int,
    turn_index: int,
    now: datetime,
    write_epoch: int,
    co_active: bool = False,
) -> TaskStack:
    if new_frame.frame_id in stack.frames or new_frame.status != "active":
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "新事项必须开放且使用新的标识。")
    if len(stack.frame_stack) + len(stack.co_active_frame_ids) >= max_open_frames:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "开放事项已达上限。")
    if co_active:
        if new_frame.domain != "sales" or stack.active_frame_id is None:
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "协同导购需要开放的主事项。")
        return TaskStack(
            active_frame_id=stack.active_frame_id,
            frame_stack=stack.frame_stack,
            co_active_frame_ids=(*stack.co_active_frame_ids, new_frame.frame_id),
            frames={**stack.frames, new_frame.frame_id: new_frame},
        )
    frames = _suspend_current(stack, now=now, turn_index=turn_index, write_epoch=write_epoch)
    frames[new_frame.frame_id] = new_frame
    return TaskStack(
        active_frame_id=new_frame.frame_id,
        frame_stack=(*stack.frame_stack, new_frame.frame_id),
        co_active_frame_ids=stack.co_active_frame_ids,
        frames=frames,
    )


def close_frame(
    stack: TaskStack, frame_id: str, *, status: Literal["completed", "cancelled", "escalated"]
) -> CloseOutcome:
    frame = stack.frames.get(frame_id)
    if frame is None or frame.status not in ("active", "suspended"):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "只能结束开放的事项。")
    _reject_pending(frame)
    main = tuple(key for key in stack.frame_stack if key != frame_id)
    closing_primary = frame_id == stack.active_frame_id
    closed = frame.model_copy(
        update={
            "status": status,
            "reconfirm_required": False,
            "suspended_at": None,
            "suspended_at_turn": None,
            "write_epoch_at_suspend": None,
        }
    )
    result = TaskStack(
        active_frame_id=None if closing_primary else stack.active_frame_id,
        frame_stack=main,
        co_active_frame_ids=tuple(k for k in stack.co_active_frame_ids if k != frame_id),
        frames={**stack.frames, frame_id: closed},
    )
    prompt = (
        TaskFrameSummary.from_frame(result.frames[main[-1]]) if closing_primary and main else None
    )
    return CloseOutcome(stack=result, resume_prompt=prompt)


def _recheck_case(frame: TaskFrame, version: int) -> TaskFrame:
    state = TypeAdapter(AfterSalesState).validate_python(frame.domain_state, strict=True)
    early = state.get("fsm_state") in (None, "INIT", "IDENTIFY_ORDER")
    entered = bool(state.get("bound_order_id") and state.get("intent"))
    # A paused intake has no case to recompute. Refreshing the binding version is enough.
    if early and not entered:
        return frame
    return frame.model_copy(
        update={
            "reconfirm_required": False,
            "domain_state": {
                **frame.domain_state,
                **eligibility_recheck(state),
                "bound_order_version": version,
                "allowed_amounts_cents": [],
            },
        }
    )


def _check_quote(
    frame: TaskFrame,
    session: Session,
    now: datetime,
    policy: PolicyConfig | None,
) -> RecheckReason | None:
    raw = frame.domain_state.get("refund_quote")
    if raw is None:
        return None
    quote = RefundQuote.model_validate(raw)
    if quote.order_id != frame.binding.order_id or quote.item_ids != (frame.binding.item_id,):
        return "refund_quote_changed"
    try:
        verify_refund_quote(session, quote, now=now, policy=policy)
    except QuoteValidityError:
        return "refund_quote_expired"
    except ShopPilotDomainError as exc:
        if exc.error_code not in (ErrorCode.INVALID_STATE, ErrorCode.VERSION_CONFLICT):
            raise
        return "refund_quote_changed"
    return None


def _review_bound_frame(
    frame: TaskFrame,
    *,
    session: Session,
    actor_user_id: str,
    now: datetime,
    policy: PolicyConfig | None,
) -> tuple[TaskFrame, RecheckReason | None, InvalidationReason | None]:
    order_id = frame.binding.order_id
    if order_id is None:
        if any(
            frame.domain_state.get(k)
            for k in ("refund_quote", "confirmation_snapshot", "order_card")
        ):
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "确认事项缺少订单绑定。")
        return frame, None, None
    order = get_order_detail(session, order_id)
    if order is None or order.user_id != actor_user_id:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到可续办的订单。")
    version_changed = order.version != frame.binding.order_version
    if version_changed:
        frame = frame.model_copy(
            update={"binding": frame.binding.model_copy(update={"order_version": order.version})}
        )
    if frame.domain == "after_sales":
        reason: RecheckReason | None = (
            "order_version_changed"
            if version_changed
            else _check_quote(frame, session, now, policy)
        )
        if reason is not None:
            return _recheck_case(frame, order.version), reason, None
    if frame.domain == "order" and frame.domain_state.get("order_card") is not None:
        editable = order.status in ("CREATED", "PAID") and order.shipped_at is None
        if not editable or version_changed:
            state = dict(frame.domain_state)
            del state["order_card"]
            frame = frame.model_copy(update={"domain_state": state, "reconfirm_required": False})
            return frame, None, "order_version_changed" if editable else "order_not_editable"
    return frame, None, None


def resume_frame(
    stack: TaskStack,
    frame_id: str,
    *,
    session: Session,
    actor_user_id: str,
    turn_index: int,
    now: datetime,
    write_epoch: int,
    write_events: Sequence[tuple[int, str]],
    settings: Settings,
    policy: PolicyConfig | None = None,
) -> ResumeOutcome:
    frame = stack.frames.get(frame_id)
    if frame is None or frame.status != "suspended":
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "只能切回挂起的事项。")
    frames = _suspend_current(stack, now=now, turn_index=turn_index, write_epoch=write_epoch)
    frame, recheck, invalidated = _review_bound_frame(
        frame,
        session=session,
        actor_user_id=actor_user_id,
        now=now,
        policy=policy,
    )
    assert frame.suspended_at is not None and frame.write_epoch_at_suspend is not None
    since = frame.suspended_at
    instant = now if now.tzinfo else now.replace(tzinfo=UTC)
    since = since if since.tzinfo else since.replace(tzinfo=UTC)
    expired = instant - since > timedelta(seconds=settings.suspended_confirm_ttl_seconds)
    epoch_at_suspend = frame.write_epoch_at_suspend
    cross_order = any(
        epoch > epoch_at_suspend and oid != frame.binding.order_id for epoch, oid in write_events
    )
    has_card = (
        frame.domain_state.get("order_card") is not None
        or frame.domain_state.get("confirmation_snapshot") is not None
    )
    frames[frame_id] = frame.model_copy(
        update={
            "status": "active",
            "suspended_at": None,
            "suspended_at_turn": None,
            "write_epoch_at_suspend": None,
            "reconfirm_required": has_card and (frame.reconfirm_required or expired or cross_order),
        }
    )
    result = TaskStack(
        active_frame_id=frame_id,
        frame_stack=(*[key for key in stack.frame_stack if key != frame_id], frame_id),
        co_active_frame_ids=stack.co_active_frame_ids,
        frames=frames,
    )
    return ResumeOutcome(stack=result, recheck_reason=recheck, invalidated_reason=invalidated)


# Both public operations are the same atomic, checked activation.
switch_frame = resume_frame
