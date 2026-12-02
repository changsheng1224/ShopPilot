"""Place one planner decision onto the task stack and pre-bind write domains."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, cast

from pydantic import JsonValue, ValidationError
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.guardrail import GuardrailDecision
from shoppilot.contracts.multi_agent import (
    SubtaskOutput,
    SubtaskSlot,
    SubtaskSpec,
    SubtaskStatus,
    TaskDispatchPlan,
)
from shoppilot.contracts.task_stack import (
    DisambiguationCard,
    EntityBinding,
    EntryContext,
    TaskFrame,
    TaskFrameSummary,
)
from shoppilot.guardrails.audit import record_guardrail_audit
from shoppilot.guardrails.input_guard import InputGuard
from shoppilot.state.entity_resolver import (
    AmbiguousResolution,
    BoundResolution,
    EntityResolver,
    ResolveRequest,
    UnresolvedResolution,
)
from shoppilot.state.task_stack import (
    CloseOutcome,
    TaskStack,
    close_frame,
    push_frame,
    resume_frame,
)

_RESUME = "是否继续办理此前挂起的【{goal}】？"
_RECONFIRM = "请重新确认这项办理，确认后才会执行。"
_INVALID = "订单状态已变化，无法继续办理原确认事项。"
_STOPPED = "已停止办理这项请求。"
_CLOSED = "这项办理已结束。"


@dataclass(frozen=True)
class Arrangement:
    stack: TaskStack
    slots: dict[str, JsonValue]
    outputs: dict[str, JsonValue]
    remaining: list[str]
    notice: str
    strict: bool
    disambiguation: dict[str, JsonValue] | None


@dataclass(frozen=True)
class _Context:
    action: str
    message: str
    user_id: str
    session_id: str
    turn_index: int
    write_epoch: int
    write_events: tuple[tuple[int, str], ...]
    now: datetime
    settings: Settings
    session: Session
    policy: PolicyConfig | None
    entry: EntryContext | None


def read_events(raw: object) -> list[tuple[int, str]]:
    if not isinstance(raw, list):
        return []
    events: list[tuple[int, str]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], str):
            events.append((int(item[0]), item[1]))
    return events


def stack_payload(stack: TaskStack) -> dict[str, object]:
    frames: dict[str, object] = {
        key: frame.model_dump(mode="json") for key, frame in stack.frames.items()
    }
    return {
        "frames": frames,
        "active_frame_id": stack.active_frame_id,
        "frame_stack": list(stack.frame_stack),
        "co_active_frame_ids": list(stack.co_active_frame_ids),
    }


def active_ids(stack: TaskStack) -> list[str]:
    return [key for key, frame in stack.frames.items() if frame.status == "active"]


def load_stack(
    frames: Mapping[str, object] | None,
    *,
    active_frame_id: str | None,
    frame_stack: list[str] | None,
    co_active_frame_ids: list[str] | None,
    slots: Mapping[str, object],
    now: datetime,
    turn_index: int,
    write_epoch: int,
    max_open_frames: int,
) -> TaskStack:
    if frames:
        return TaskStack.model_validate(
            {
                "frames": frames,
                "active_frame_id": active_frame_id,
                "frame_stack": frame_stack or [],
                "co_active_frame_ids": co_active_frame_ids or [],
            }
        )
    from shoppilot.graphs.legacy_checkpoint import upgrade_slot_checkpoint

    return upgrade_slot_checkpoint(
        slots,
        now=now,
        turn_index=turn_index,
        write_epoch=write_epoch,
        max_open_frames=max_open_frames,
    )


def absorb_completed(
    stack: TaskStack, slots: Mapping[str, object]
) -> tuple[TaskStack, str]:
    """Copy specialist checkpoints onto active frames and pop finished primary work."""
    prompt = ""
    for key, raw in slots.items():
        frame = stack.frames.get(key)
        if frame is None or frame.status != "active":
            continue
        slot = SubtaskSlot.model_validate(raw)
        stack = _replace(stack, _refresh(frame, slot))
        if slot.status in ("active", "awaiting_user"):
            continue
        outcome = _finish(stack, key, slot.status)
        stack = outcome.stack
        if outcome.resume_prompt is not None:
            prompt = _RESUME.format(goal=outcome.resume_prompt.goal)
    return stack, prompt


def arrange_turn(
    plan: TaskDispatchPlan,
    slots: Mapping[str, object],
    stack: TaskStack,
    *,
    message: str,
    user_id: str,
    session_id: str,
    turn_index: int,
    write_epoch: int,
    write_events: list[tuple[int, str]],
    now: datetime,
    settings: Settings,
    session: Session,
    policy: PolicyConfig | None,
    entry: EntryContext | None,
) -> Arrangement:
    context = _Context(
        plan.action,
        message,
        user_id,
        session_id,
        turn_index,
        write_epoch,
        tuple(write_events),
        now,
        settings,
        session,
        policy,
        entry,
    )
    try:
        return _arrange(plan, slots, stack, context)
    except ShopPilotDomainError as exc:
        if exc.error_code != ErrorCode.INVALID_STATE:
            raise
        raise ValueError(exc.message) from exc


def _arrange(
    plan: TaskDispatchPlan,
    slots: Mapping[str, object],
    stack: TaskStack,
    context: _Context,
) -> Arrangement:
    if plan.action == "clarify":
        return Arrangement(stack, {}, {}, [], plan.clarification_question or "", False, None)
    stack, changed, outputs, notice = _close_requested(stack, plan, slots)
    remaining: list[str] = []
    strict = False
    public: dict[str, JsonValue] | None = None
    ordered = sorted(plan.subtasks, key=lambda spec: spec.domain == "sales")
    for spec in ordered:
        stack, slot, output, spec_strict, card = _activate(stack, spec, slots, context)
        changed[spec.subtask_id] = slot.model_dump(mode="json")
        if output is None:
            remaining.append(spec.subtask_id)
        else:
            outputs[spec.subtask_id] = output.model_dump(mode="json")
        strict = strict or spec_strict
        if card is not None:
            public = card.model_dump(mode="json")
    return Arrangement(stack, changed, outputs, remaining, notice, strict, public)


def _close_requested(
    stack: TaskStack, plan: TaskDispatchPlan, slots: Mapping[str, object]
) -> tuple[TaskStack, dict[str, JsonValue], dict[str, JsonValue], str]:
    changed: dict[str, JsonValue] = {}
    outputs: dict[str, JsonValue] = {}
    notice = ""
    if plan.action not in ("abandon_subtask", "close_frame"):
        return stack, changed, outputs, notice
    closing = plan.action == "close_frame"
    message = _CLOSED if closing else _STOPPED
    slot_status: SubtaskStatus = "completed" if closing else "abandoned"
    for key in plan.abandoned_subtask_ids:
        outcome = (
            close_frame(stack, key, status="completed")
            if closing
            else close_frame(stack, key, status="cancelled")
        )
        stack = outcome.stack
        slot = SubtaskSlot.model_validate(slots[key]).model_copy(
            update={"status": slot_status, "domain_state": {}}
        )
        changed[key] = slot.model_dump(mode="json")
        outputs[key] = SubtaskOutput(
            subtask_id=key, domain=slot.domain, status=slot_status, draft_message=message
        ).model_dump(mode="json")
        if outcome.resume_prompt is not None:
            notice = _RESUME.format(goal=outcome.resume_prompt.goal)
    return stack, changed, outputs, notice


def _activate(
    stack: TaskStack,
    spec: SubtaskSpec,
    slots: Mapping[str, object],
    context: _Context,
) -> tuple[TaskStack, SubtaskSlot, SubtaskOutput | None, bool, DisambiguationCard | None]:
    slot = _working_slot(slots, spec)
    if context.action == "resume_frame":
        stack, slot, output = _resume(stack, slot, context)
        if output is not None:
            return stack, slot, output, False, None
    else:
        stack = _place(stack, slot, context)
    frame = stack.frames.get(slot.subtask_id)
    if frame is not None and frame.status == "active" and frame.reconfirm_required:
        stack, waiting, output = _reconfirm(stack, slot, frame, context.turn_index)
        return stack, waiting, output, False, None
    checked = _precheck(stack, slot, spec, context)
    placed = _limit_shop(checked.slot, context.entry)
    frame = stack.frames.get(placed.subtask_id)
    if frame is not None and frame.status == "active":
        stack = _replace(
            stack,
            frame.model_copy(
                update={
                    "goal": placed.goal,
                    "binding": _binding(placed, frame.binding),
                    "domain_state": dict(placed.domain_state),
                }
            ),
        )
    return stack, placed, checked.output, checked.strict, checked.card


def _working_slot(slots: Mapping[str, object], spec: SubtaskSpec) -> SubtaskSlot:
    raw = slots.get(spec.subtask_id)
    slot = (
        SubtaskSlot.model_validate(raw)
        if raw is not None
        else SubtaskSlot(
            subtask_id=spec.subtask_id, domain=spec.domain, goal=spec.goal, status="active"
        )
    )
    return slot.model_copy(update={"goal": spec.goal, "status": "active"})


def _place(stack: TaskStack, slot: SubtaskSlot, context: _Context) -> TaskStack:
    current = stack.frames.get(slot.subtask_id)
    if current is not None and current.status == "suspended":
        raise ValueError("Suspended work resumes through resume_frame.")
    if current is not None and current.status != "active":
        stack = _drop_closed(stack, slot.subtask_id)
        current = None
    if current is not None:
        return _replace(stack, current.model_copy(update={"goal": slot.goal}))
    # V05 can prepare a second writer beside an open card. Only an explicit
    # interruption suspends that card; the extra writer stays on its slot.
    if context.action in ("dispatch", "continue") and stack.active_frame_id is not None:
        if slot.domain != "sales":
            return stack
    frame = TaskFrame(
        frame_id=slot.subtask_id,
        domain=slot.domain,
        goal=slot.goal,
        binding=_binding(slot, EntityBinding()),
        domain_state=dict(slot.domain_state),
    )
    return push_frame(
        stack,
        frame,
        max_open_frames=context.settings.max_open_task_frames,
        turn_index=context.turn_index,
        now=context.now,
        write_epoch=context.write_epoch,
        co_active=slot.domain == "sales" and stack.active_frame_id is not None,
    )


def _resume(
    stack: TaskStack, slot: SubtaskSlot, context: _Context
) -> tuple[TaskStack, SubtaskSlot, SubtaskOutput | None]:
    outcome = resume_frame(
        stack,
        slot.subtask_id,
        session=context.session,
        actor_user_id=context.user_id,
        turn_index=context.turn_index,
        now=context.now,
        write_epoch=context.write_epoch,
        write_events=context.write_events,
        settings=context.settings,
        policy=context.policy,
    )
    frame = outcome.stack.frames[slot.subtask_id]
    slot = _project(slot, frame)
    if outcome.invalidated_reason is not None:
        closed = close_frame(outcome.stack, slot.subtask_id, status="completed")
        done = slot.model_copy(update={"status": "completed"})
        return closed.stack, done, _text(done, "completed", _INVALID)
    return outcome.stack, slot, None


@dataclass(frozen=True)
class _Precheck:
    slot: SubtaskSlot
    output: SubtaskOutput | None = None
    strict: bool = False
    card: DisambiguationCard | None = None


def _precheck(
    stack: TaskStack, slot: SubtaskSlot, spec: SubtaskSpec, context: _Context
) -> _Precheck:
    if not _needs_resolver(spec, slot, context.entry):
        return _Precheck(slot)
    request = ResolveRequest(
        user_id=context.user_id,
        message=context.message,
        frame_id=slot.subtask_id,
        domain=spec.domain,
        scope=_scope(spec),
        now=context.now,
        clues=spec.entity_clues,
        current_binding=_current_binding(stack, slot.subtask_id),
        suspended_binding=_suspended_binding(stack),
        pending_card=_pending_card(slot),
        entry=context.entry,
    )
    result = EntityResolver(context.session).resolve(request)
    if isinstance(result, BoundResolution):
        return _Precheck(_bind(slot, result.binding))
    if isinstance(result, AmbiguousResolution):
        public, strict = _public_card(result.card)
        strict = strict or result.output_strict_mode
        return _Precheck(
            _hold_card(slot, result.card), _options(slot, public, strict), strict, public
        )
    if isinstance(result, UnresolvedResolution) and not result.defer:
        if result.foreign_order:
            record_guardrail_audit(
                context.session,
                session_id=context.session_id,
                blocked_content=context.message,
                decision=GuardrailDecision(
                    layer="tool",
                    allowed=False,
                    rule_id="tool.ownership",
                    violation_type="IDOR",
                    latency_ms=0.0,
                    fallback_action="safe_template",
                ),
            )
            denied = slot.model_copy(update={"status": "error"})
            return _Precheck(
                denied,
                SubtaskOutput(
                    subtask_id=denied.subtask_id,
                    domain=denied.domain,
                    status="error",
                    draft_message=result.message,
                    error_code=ErrorCode.FORBIDDEN_ACCESS,
                ),
            )
        waiting = slot.model_copy(update={"status": "awaiting_user"})
        return _Precheck(waiting, _text(waiting, "awaiting_user", result.message))
    return _Precheck(slot)


def _limit_shop(slot: SubtaskSlot, entry: EntryContext | None) -> SubtaskSlot:
    if slot.domain != "sales" or entry is None or entry.entry_type != "shop" or not entry.shop_id:
        return slot
    return slot.model_copy(
        update={"domain_state": {**slot.domain_state, "entry_shop_id": entry.shop_id}}
    )


def _needs_resolver(spec: SubtaskSpec, slot: SubtaskSlot, entry: EntryContext | None) -> bool:
    if spec.domain == "sales":
        return False
    if spec.entity_clues is not None or _pending_card(slot) is not None:
        return True
    # An order page is itself the entity, even when the planner extracted no clues.
    if entry is not None and entry.entry_type == "order":
        return True
    # No clues must still reach the resolver. It defers when the message has no signal.
    return not _has_binding(slot)


def _has_binding(slot: SubtaskSlot) -> bool:
    raw = slot.domain_state.get("active_binding")
    return slot.order_id is not None or (
        isinstance(raw, dict) and isinstance(raw.get("order_id"), str)
    )


def _scope(spec: SubtaskSpec) -> Literal["order", "item"]:
    order_level = any(word in spec.goal for word in ("地址", "改址", "取消", "物流"))
    if spec.domain == "after_sales" and not order_level:
        return "item"
    return "order"


def _pending_card(slot: SubtaskSlot) -> DisambiguationCard | None:
    raw = slot.domain_state.get("disambiguation")
    if not isinstance(raw, dict):
        return None
    return DisambiguationCard.model_validate(raw)


def _current_binding(stack: TaskStack, frame_id: str) -> EntityBinding | None:
    frame = stack.frames.get(frame_id)
    if frame is None or frame.binding.order_id is None:
        return None
    return frame.binding


def _suspended_binding(stack: TaskStack) -> EntityBinding | None:
    for frame in stack.frames.values():
        if frame.status == "suspended" and frame.binding.order_id is not None:
            return frame.binding
    return None


def _bind(slot: SubtaskSlot, binding: EntityBinding) -> SubtaskSlot:
    state = dict(slot.domain_state)
    state.pop("disambiguation", None)
    state.pop("pending_disambiguation", None)
    state["active_binding"] = binding.model_dump(mode="json")
    return slot.model_copy(
        update={
            "status": "active",
            "order_id": binding.order_id,
            "item_id": binding.item_id,
            "sku_id": binding.sku_id or slot.sku_id,
            "shop_id": binding.shop_id or slot.shop_id,
            "order_version": binding.order_version,
            "domain_state": state,
        }
    )


def _hold_card(slot: SubtaskSlot, card: DisambiguationCard) -> SubtaskSlot:
    state = dict(slot.domain_state)
    state["disambiguation"] = card.model_dump(mode="json")
    state["pending_disambiguation"] = True
    return slot.model_copy(update={"status": "awaiting_user", "domain_state": state})


def _public_card(card: DisambiguationCard) -> tuple[DisambiguationCard, bool]:
    options = []
    strict = False
    for index, option in enumerate(card.options, start=1):
        name_risk = InputGuard.inspect_external_text(option.product_name)
        spec_risk = InputGuard.inspect_external_text(option.specs_summary)
        risky = name_risk != "none" or spec_risk != "none"
        strict = strict or risky
        options.append(
            option.model_copy(
                update={
                    "product_name": option.product_name if name_risk == "none" else f"选项{index}",
                    "specs_summary": option.specs_summary if spec_risk == "none" else "规格已隐藏",
                }
            )
        )
    return card.model_copy(update={"options": tuple(options)}), strict


def _options(slot: SubtaskSlot, card: DisambiguationCard, strict: bool) -> SubtaskOutput:
    lines = [card.prompt]
    for index, option in enumerate(card.options, start=1):
        lines.append(
            f"{index}. {option.order_id} {option.product_name} "
            f"{option.specs_summary} {_yuan(option.paid_cents)}"
        )
    return SubtaskOutput(
        subtask_id=slot.subtask_id,
        domain=slot.domain,
        status="awaiting_user",
        draft_message="\n".join(lines),
        user_action_needed=card.prompt,
        allowed_amounts_cents=tuple(option.paid_cents for option in card.options),
        structured_facts={
            "disambiguation": card.model_dump(mode="json"),
            "strict_mode": strict,
        },
    )


def _text(slot: SubtaskSlot, status: SubtaskStatus, message: str) -> SubtaskOutput:
    return SubtaskOutput(
        subtask_id=slot.subtask_id, domain=slot.domain, status=status, draft_message=message
    )


def _yuan(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d} 元"


def _reconfirm(
    stack: TaskStack, slot: SubtaskSlot, frame: TaskFrame, turn_index: int
) -> tuple[TaskStack, SubtaskSlot, SubtaskOutput]:
    domain = dict(frame.domain_state)
    text, amounts, facts = _reconfirm_body(domain, turn_index)
    message = f"{_RECONFIRM}\n{text}".strip()
    waiting = slot.model_copy(update={"status": "awaiting_user", "domain_state": domain})
    shown = frame.model_copy(update={"reconfirm_required": False, "domain_state": domain})
    return (
        _replace(stack, shown),
        waiting,
        SubtaskOutput(
            subtask_id=waiting.subtask_id,
            domain=waiting.domain,
            status="awaiting_user",
            draft_message=message,
            user_action_needed=message,
            allowed_amounts_cents=tuple(amounts),
            structured_facts=facts,
        ),
    )


def _reconfirm_body(
    domain: dict[str, JsonValue], turn_index: int
) -> tuple[str, list[int], dict[str, JsonValue]]:
    raw = domain.get("order_card")
    if isinstance(raw, dict):
        try:
            from shoppilot.agents.order_agent import OrderCard

            card = OrderCard.model_validate(raw).model_copy(update={"shown_turn": turn_index})
        except ValidationError:
            return "", [], {}
        wire = card.model_dump(mode="json")
        domain["order_card"] = wire
        return card.message(), [], {"order_card": wire}
    snapshot = domain.get("confirmation_snapshot")
    if isinstance(snapshot, dict):
        return _after_sales_card(domain, snapshot)
    return "", [], {}


def _after_sales_card(
    domain: dict[str, JsonValue], snapshot: dict[str, JsonValue]
) -> tuple[str, list[int], dict[str, JsonValue]]:
    from shoppilot.contracts.fsm import ConfirmationSnapshot
    from shoppilot.contracts.policy import RefundQuote
    from shoppilot.graphs.nodes import _card
    from shoppilot.graphs.state import AfterSalesState

    card = ConfirmationSnapshot.model_validate(snapshot)
    quote = domain.get("refund_quote")
    if isinstance(quote, dict):
        try:
            RefundQuote.model_validate(quote)
        except ValidationError:
            quote = None
    else:
        quote = None
    text = _card(card, cast(AfterSalesState, domain))
    amounts = [
        cents for cents in (card.refund_cents, card.shipping_refund_cents) if isinstance(cents, int)
    ]
    facts: dict[str, JsonValue] = {
        "fsm_state": domain.get("fsm_state")
        if isinstance(domain.get("fsm_state"), str)
        else "AWAITING_USER_CONFIRM",
        "confirmation_snapshot": card.model_dump(mode="json"),
    }
    intent = domain.get("intent")
    if isinstance(intent, str):
        facts["intent"] = intent
    if isinstance(quote, dict):
        facts["refund_quote"] = quote
    return text, amounts, facts


def _project(slot: SubtaskSlot, frame: TaskFrame) -> SubtaskSlot:
    binding = frame.binding
    return slot.model_copy(
        update={
            "goal": frame.goal,
            "order_id": binding.order_id,
            "item_id": binding.item_id,
            "sku_id": binding.sku_id or slot.sku_id,
            "shop_id": binding.shop_id or slot.shop_id,
            "order_version": binding.order_version,
            "domain_state": dict(frame.domain_state),
        }
    )


def _binding(slot: SubtaskSlot, previous: EntityBinding) -> EntityBinding:
    raw = slot.domain_state.get("active_binding")
    if isinstance(raw, dict):
        return EntityBinding.model_validate(raw)
    if slot.order_id is None:
        return previous
    same = previous.order_id == slot.order_id and previous.item_id == slot.item_id
    return EntityBinding(
        order_id=slot.order_id,
        item_id=slot.item_id,
        sku_id=slot.sku_id,
        shop_id=slot.shop_id,
        order_version=slot.order_version,
        confirmed_by_user=previous.confirmed_by_user if same else False,
        binding_source=(
            previous.binding_source if same and previous.binding_source else "explicit_id"
        ),
    )


def _refresh(frame: TaskFrame, slot: SubtaskSlot) -> TaskFrame:
    return frame.model_copy(
        update={
            "goal": slot.goal,
            "binding": _binding(slot, frame.binding),
            "domain_state": dict(slot.domain_state),
        }
    )


def _replace(stack: TaskStack, frame: TaskFrame) -> TaskStack:
    return stack.model_copy(update={"frames": {**stack.frames, frame.frame_id: frame}})


def _drop_closed(stack: TaskStack, frame_id: str) -> TaskStack:
    frames = {key: frame for key, frame in stack.frames.items() if key != frame_id}
    return stack.model_copy(update={"frames": frames})


def _finish(stack: TaskStack, frame_id: str, status: SubtaskStatus) -> CloseOutcome:
    if status == "abandoned":
        return close_frame(stack, frame_id, status="cancelled")
    if status == "escalated":
        return close_frame(stack, frame_id, status="escalated")
    if status == "completed":
        return close_frame(stack, frame_id, status="completed")
    return _close_error(stack, frame_id)


def _close_error(stack: TaskStack, frame_id: str) -> CloseOutcome:
    frame = stack.frames[frame_id].model_copy(
        update={
            "status": "error",
            "reconfirm_required": False,
            "suspended_at": None,
            "suspended_at_turn": None,
            "write_epoch_at_suspend": None,
        }
    )
    closing = frame_id == stack.active_frame_id
    main = tuple(key for key in stack.frame_stack if key != frame_id)
    result = TaskStack(
        active_frame_id=None if closing else stack.active_frame_id,
        frame_stack=main,
        co_active_frame_ids=tuple(key for key in stack.co_active_frame_ids if key != frame_id),
        frames={**stack.frames, frame_id: frame},
    )
    prompt = TaskFrameSummary.from_frame(result.frames[main[-1]]) if closing and main else None
    return CloseOutcome(stack=result, resume_prompt=prompt)
