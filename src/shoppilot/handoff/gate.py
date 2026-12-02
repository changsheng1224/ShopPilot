"""Prepare a handoff once, then wait where a resume cannot repeat that work."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from pydantic import JsonValue, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.dto import AfterSalesType
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatRequest
from shoppilot.contracts.handoff import HumanDecideRequest, HumanDecisionAuditDTO
from shoppilot.contracts.multi_agent import DisputeEvidenceBundle
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.policy import ReasonCode
from shoppilot.contracts.task_stack import TaskFrame
from shoppilot.db.models import (
    HandoffPackageRecord,
    HumanDecisionAudit,
    SessionMessage,
    SupportSession,
)
from shoppilot.guardrails.audit import record_guardrail_audit
from shoppilot.guardrails.input_guard import InputGuard
from shoppilot.handoff.ownership import (
    append_session_message,
    ensure_session,
    release_to_ai,
    resolve_session,
    transition_to_pending_handoff,
)
from shoppilot.handoff.package import build_and_save_handoff_package
from shoppilot.handoff.triggers import HandoffTrigger, authority_trigger, evaluate_handoff_trigger
from shoppilot.llm.provider import ChatModelProtocol
from shoppilot.pricing.refund import calculate_refund_quote
from shoppilot.services.mutations import HumanApprovalOverride, create_after_sales_request

if TYPE_CHECKING:
    from shoppilot.agents.aggregator import ModelFor

_WAITING = "人工客服正在处理，我已记下您的消息，请稍候。"
_COMFORT = "已为您转接人工客服，请稍候。"
_RESOLVED = "该会话已结束，未完成事项请开启新会话。"
_REASONS = frozenset(
    {
        "NO_REASON",
        "QUALITY_DEFECT",
        "DAMAGED",
        "WRONG_ITEM",
        "NOT_AS_DESCRIBED",
        "DELAYED",
        "OTHER",
    }
)
_REFUND_TYPES = frozenset({"RETURN_REFUND", "REFUND_ONLY"})


class BuyerAdmission:
    """Whether this buyer turn may enter the graph, and any handoff it already triggered."""

    def __init__(
        self,
        *,
        invoke_graph: bool,
        input_allowed: bool = True,
        waiting_reply: str = "",
        ownership_state: str | None = None,
        handoff_id: str | None = None,
        handoff_request: HandoffTrigger | None = None,
    ) -> None:
        self.invoke_graph = invoke_graph
        self.input_allowed = input_allowed
        self.waiting_reply = waiting_reply
        self.ownership_state = ownership_state
        self.handoff_id = handoff_id
        self.handoff_request = handoff_request


def admit_buyer_turn(
    session: Session, settings: Settings, request: ChatRequest
) -> BuyerAdmission:
    """Persist an allowed message only after the caller has checked identity and entry."""
    inspected = InputGuard.inspect_user_input(
        request.message, max_chars=settings.guardrail_max_input_chars
    )
    row = session.get(SupportSession, request.session_id)
    if row is not None and row.user_id != request.user_id:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
    if row is not None and row.ownership_state == "RESOLVED":
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, _RESOLVED)
    if row is not None and row.ownership_state in {"PENDING_HANDOFF", "HUMAN_OWNED"}:
        if inspected.decision.allowed:
            append_session_message(
                session, request.session_id, "buyer", request.user_id, inspected.sanitized_text
            )
        else:
            record_guardrail_audit(
                session,
                session_id=request.session_id,
                decision=inspected.decision,
                blocked_content=request.message,
            )
        return BuyerAdmission(
            invoke_graph=False,
            waiting_reply=_WAITING,
            ownership_state=row.ownership_state,
            handoff_id=_latest_handoff_id(session, request.session_id),
        )
    if not inspected.decision.allowed:
        return BuyerAdmission(invoke_graph=True, input_allowed=False)
    text = inspected.sanitized_text or request.message
    if row is None:
        # A neutral first turn must not write before the graph. Another session may be
        # inside a specialist transaction, and SQLite would keep that lock through the model.
        draft = SupportSession(
            session_id=request.session_id,
            user_id=request.user_id,
            ownership_state="AI_ACTIVE",
            ownership_version=1,
            consecutive_clarify_count=0,
            sentiment_escalation_turns=0,
        )
        trigger = evaluate_handoff_trigger(session, draft, settings, message=text)
        if trigger is None and (
            draft.sentiment_escalation_turns or draft.consecutive_clarify_count
        ):
            session.add(draft)
        return BuyerAdmission(invoke_graph=True, handoff_request=trigger)
    trigger = evaluate_handoff_trigger(session, row, settings, message=text)
    return BuyerAdmission(invoke_graph=True, handoff_request=trigger)


def remember_buyer_message(session: Session, session_id: str, user_id: str, content: str) -> None:
    """Store the buyer line once the turn can finish, without duplicating a saved copy."""
    if not content.strip():
        return
    ensure_session(session, session_id, user_id)
    latest = session.scalar(
        select(SessionMessage)
        .where(SessionMessage.session_id == session_id)
        .order_by(SessionMessage.created_at.desc(), SessionMessage.message_id.desc())
        .limit(1)
    )
    if latest is not None and latest.sender == "buyer" and latest.content == content:
        return
    append_session_message(session, session_id, "buyer", user_id, content)


def handoff_trigger_from_state(state: Mapping[str, object]) -> HandoffTrigger | None:
    raw = state.get("handoff_request")
    if isinstance(raw, dict):
        return HandoffTrigger.model_validate(raw)
    return _trigger_from_outputs(state)


def run_prepare_handoff(
    session: Session,
    settings: Settings,
    models: ModelFor,
    state: Mapping[str, object],
    now: datetime,
) -> dict[str, object]:
    """Transition and save one package. The wait node has not started, so this runs once."""
    trigger = handoff_trigger_from_state(state)
    if trigger is None:
        return {}
    session_id = _text(state.get("session_id"))
    remember_buyer_message(
        session, session_id, _text(state.get("user_id")), _text(state.get("user_message"))
    )
    row = session.get(SupportSession, session_id)
    if row is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Session not found.")
    already_pending = row.ownership_state == "PENDING_HANDOFF"
    owned = transition_to_pending_handoff(session, session_id, trigger.reason_code)
    if already_pending:
        existing = _latest_package(session, session_id)
        if existing is not None:
            return _prepared(existing.handoff_id, owned.ownership_state, _context(state))
    context = _context(state)
    reference = _reference_quote(session, context, now)
    pending: dict[str, JsonValue] = {"summary": trigger.pending_decision_summary, **context}
    if reference is not None:
        pending["reference_quote"] = reference
    outputs = {
        **cast(dict[str, dict[str, object]], state.get("published_subtasks", {})),
        **cast(dict[str, dict[str, object]], state.get("subtask_outputs", {})),
    }
    package = build_and_save_handoff_package(
        session,
        session_id=session_id,
        trigger=trigger,
        order_ids=_order_ids(state, context),
        frames=_frames(state),
        visual_evidence=tuple(
            VisualEvidence.model_validate(image)
            for image in cast(list[object], state.get("visual_evidences", []))
        ),
        dispute_evidence=tuple(
            DisputeEvidenceBundle.model_validate(output["dispute_bundle"])
            for output in outputs.values()
            if output.get("dispute_bundle") is not None
        ),
        model=_suggestion_model(models),
        pending_decision=pending,
    )
    return _prepared(package.handoff_id, owned.ownership_state, context)


def _record_human_decision(
    session: Session, session_id: str, body: HumanDecideRequest, handoff_id: str
) -> HumanDecisionAuditDTO:
    row = session.get(SupportSession, session_id)
    if row is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Session not found.")
    if row.ownership_state != "HUMAN_OWNED" or row.assigned_human_id != body.human_agent_id:
        raise ShopPilotDomainError(ErrorCode.FORBIDDEN_ACCESS, "只有当前坐席可以裁决。")
    approval_id = uuid4().hex
    session.add(
        HumanDecisionAudit(
            approval_id=approval_id,
            session_id=session_id,
            handoff_id=handoff_id,
            human_agent_id=body.human_agent_id,
            decision=body.decision,
            reason=body.reason,
            approved_refund_cents=body.approved_refund_cents,
        )
    )
    session.flush()
    stored = session.get(HumanDecisionAudit, approval_id)
    if stored is None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "人工裁决没有写入。")
    session.refresh(stored)
    return HumanDecisionAuditDTO.model_validate(stored)


def apply_human_decision(
    session: Session, state: Mapping[str, object], body: HumanDecideRequest, now: datetime
) -> tuple[HumanDecisionAuditDTO, dict[str, object]]:
    session_id = _text(state.get("session_id"))
    handoff_id = _text(state.get("handoff_id"))
    actor = body.human_agent_id
    audit = _record_human_decision(session, session_id, body, handoff_id)
    ownership = "HUMAN_OWNED"
    if body.decision == "return_to_ai":
        release_to_ai(session, session_id, actor)
        reply, ownership = "已转回智能客服，请继续说明您的需求。", "AI_ACTIVE"
    elif body.decision == "resolve":
        resolve_session(session, session_id, "human_agent", actor)
        reply, ownership = "会话已结束。", "RESOLVED"
    elif body.decision == "reject":
        reply = body.message_to_buyer or body.reason
    else:
        reply = body.message_to_buyer or "人工已同意这笔退款申请。"
    append_session_message(session, session_id, "human_agent", actor, reply)
    if body.decision == "approve":
        # The mutation commits its receipt, the pending audit and the reply together.
        _approve(session, state, audit, now)
    update: dict[str, object] = {"reply": reply, "ownership_state": ownership}
    if ownership == "AI_ACTIVE":
        update.update(
            handoff_id=None, handoff_context={}, handoff_request=None, handoff_prepared=False
        )
    return audit, update


def _approve(
    session: Session,
    state: Mapping[str, object],
    audit: HumanDecisionAuditDTO,
    now: datetime,
) -> None:
    approved = audit.approved_refund_cents
    if approved is None:
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "审批金额缺失。")
    context = _stored_context(state)
    reason = _reason(context.get("reason_code"))
    kind = context.get("after_sales_type")
    if kind not in _REFUND_TYPES:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "当前挂起没有可重算的退款。")
    quote = calculate_refund_quote(
        session,
        order_id=context["order_id"],
        item_ids=(context["item_id"],),
        reason_code=reason,
        now=now,
    )
    if approved > quote.max_refundable_cents:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "审批金额超过当前可退金额。")
    create_after_sales_request(
        session,
        idempotency_key=f"handoff:{_text(state.get('handoff_id'))}:approve",
        order_id=quote.order_id,
        item_id=context["item_id"],
        expected_order_version=quote.order_version,
        after_sales_type=cast(AfterSalesType, kind),
        refund_cents=approved,
        shipping_refund_cents=(
            quote.shipping_refund_cents
            if kind == "RETURN_REFUND" or approved == quote.max_refundable_cents
            else 0
        ),
        reason="人工特批退款",
        reason_code=quote.reason_code,
        support_session_id=_text(state.get("session_id")),
        human_approval=HumanApprovalOverride(
            human_agent_id=audit.human_agent_id,
            approval_id=audit.approval_id,
            approved_refund_cents=approved,
        ),
    )


def _trigger_from_outputs(state: Mapping[str, object]) -> HandoffTrigger | None:
    outputs = state.get("subtask_outputs")
    if not isinstance(outputs, dict):
        return None
    for raw in outputs.values():
        trigger = _output_trigger(raw)
        if trigger is not None:
            return trigger
    return None


def _output_trigger(raw: object) -> HandoffTrigger | None:
    if not isinstance(raw, dict):
        return None
    facts = raw.get("structured_facts")
    if not isinstance(facts, dict):
        return None
    eligibility = facts.get("eligibility_result")
    if not isinstance(eligibility, dict) or eligibility.get("decision") != "require_human":
        return None
    rule = eligibility.get("policy_rule_id")
    rule_id = rule if isinstance(rule, str) else ""
    domain = raw.get("domain")
    return authority_trigger(rule_id, domain if isinstance(domain, str) else None)


def _context(state: Mapping[str, object]) -> dict[str, str]:
    slots = state.get("subtask_slots")
    outputs = state.get("subtask_outputs")
    if not isinstance(slots, dict) or not isinstance(outputs, dict):
        return {}
    for key, output in outputs.items():
        if _output_trigger(output) is not None:
            return _slot_context(slots.get(key))
    return {}


def _slot_context(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict) or raw.get("domain") != "after_sales":
        return {}
    facts = raw.get("domain_state")
    domain_state = facts if isinstance(facts, dict) else {}
    order_id = raw.get("order_id") or domain_state.get("bound_order_id")
    item_id = raw.get("item_id") or domain_state.get("bound_item_id")
    if not isinstance(order_id, str) or not isinstance(item_id, str):
        return {}
    reason = domain_state.get("reason_code")
    intent = domain_state.get("intent")
    return {
        "order_id": order_id,
        "item_id": item_id,
        "reason_code": reason if isinstance(reason, str) else "OTHER",
        "after_sales_type": intent if isinstance(intent, str) else "",
    }


def _stored_context(state: Mapping[str, object]) -> dict[str, str]:
    raw = state.get("handoff_context")
    if not isinstance(raw, dict):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "挂起时没有留下可重算的订单。")
    context = {str(key): value for key, value in raw.items() if isinstance(value, str)}
    if "order_id" not in context or "item_id" not in context:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "挂起时没有留下可重算的订单。")
    return context


def _reference_quote(
    session: Session, context: Mapping[str, str], now: datetime
) -> dict[str, JsonValue] | None:
    if "order_id" not in context or "item_id" not in context:
        return None
    reason_code = context.get("reason_code")
    if reason_code not in _REASONS:
        return None
    reason = cast(ReasonCode, reason_code)
    try:
        quote = calculate_refund_quote(
            session,
            order_id=context["order_id"],
            item_ids=(context["item_id"],),
            reason_code=reason,
            now=now,
        )
    except ShopPilotDomainError:
        return None
    return {
        "order_id": quote.order_id,
        "order_version": quote.order_version,
        "item_ids": list(quote.item_ids),
        "reason_code": quote.reason_code,
        "max_refundable_cents": quote.max_refundable_cents,
        "shipping_refund_cents": quote.shipping_refund_cents,
    }


def _frames(state: Mapping[str, object]) -> tuple[TaskFrame, ...]:
    raw_frames = state.get("frames")
    if not isinstance(raw_frames, dict):
        return ()
    parsed: list[TaskFrame] = []
    for raw in raw_frames.values():
        if not isinstance(raw, dict):
            continue
        try:
            parsed.append(TaskFrame.model_validate(raw))
        except ValidationError:
            continue
    return tuple(parsed)


def _suggestion_model(models: ModelFor) -> ChatModelProtocol | None:
    try:
        return models("handoff")
    except ShopPilotDomainError as exc:
        if exc.error_code != ErrorCode.LLM_UNAVAILABLE:
            raise
        return None
    except (AssertionError, KeyError, ValueError):
        # Test doubles and routers without a handoff script must not block the suspend.
        return None


def _prepared(
    handoff_id: str, ownership_state: str, context: dict[str, str]
) -> dict[str, object]:
    return {
        "handoff_id": handoff_id,
        "ownership_state": ownership_state,
        "handoff_context": context,
        "handoff_prepared": True,
        "reply": _COMFORT,
    }


def _latest_package(session: Session, session_id: str) -> HandoffPackageRecord | None:
    return session.scalar(
        select(HandoffPackageRecord)
        .where(HandoffPackageRecord.session_id == session_id)
        .order_by(HandoffPackageRecord.created_at.desc(), HandoffPackageRecord.handoff_id.desc())
        .limit(1)
    )


def _latest_handoff_id(session: Session, session_id: str) -> str | None:
    found = _latest_package(session, session_id)
    return None if found is None else found.handoff_id


def _order_ids(state: Mapping[str, object], context: Mapping[str, str]) -> tuple[str, ...]:
    sources = [context, cast(Mapping[str, object], state.get("entry_context") or {})]
    slots = cast(Mapping[str, Mapping[str, object]], state.get("subtask_slots", {}))
    sources.extend(slots.values())
    return tuple(order for source in sources if isinstance(order := source.get("order_id"), str))


def _reason(value: str | None) -> ReasonCode:
    if value not in _REASONS:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "挂起时没有留下退款原因。")
    return cast(ReasonCode, value)


def _text(value: object) -> str:
    if isinstance(value, str) and value.strip():
        return value
    raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "缺少会话或坐席标识。")
