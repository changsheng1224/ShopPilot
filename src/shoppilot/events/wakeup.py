"""Find a buyer's open tasks, refresh them from the database, and prebind an explicit resume."""

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.contracts.common import AgentDomain
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.events import ServiceTaskDTO
from shoppilot.contracts.fsm import ChatRequest
from shoppilot.contracts.guardrail import GuardrailDecision
from shoppilot.contracts.task_stack import EntityBinding, TaskFrame
from shoppilot.db.models import AfterSales, Order, ServiceTask, TaskNotification
from shoppilot.events.service_tasks import (
    after_sales_goal,
    after_sales_summary,
    business_still_open,
    ensure_support_session,
    stages_for_after_sales,
)
from shoppilot.guardrails.audit import record_guardrail_audit

_RESUME_HINTS = ("继续办", "昨天的退货", "补填单号", "查退款进度", "继续办理")
_DOMAINS: dict[str, AgentDomain] = {
    "sales": "sales",
    "order": "order",
    "after_sales": "after_sales",
    "dispute": "dispute",
}


@dataclass(frozen=True)
class ServiceResume:
    tasks: tuple[ServiceTaskDTO, ...] = ()
    frame: TaskFrame | None = None


def prepare_service_resume(
    session: Session, request: ChatRequest, *, new_session: bool, now: datetime | None = None
) -> ServiceResume:
    """Refresh open tasks for a new session, or prebind the task the buyer explicitly chose."""
    if request.wakeup_notification_id:
        return _from_notification(session, request, now)
    if request.resume_service_task_id:
        chosen = _owned_task(session, request)
        refreshed = refresh_service_task(session, chosen)
        _follow_session(session, refreshed, request.session_id)
        return ServiceResume((ServiceTaskDTO.model_validate(refreshed),), _frame(refreshed))
    if not new_session:
        return ServiceResume()
    rows = [refresh_service_task(session, row) for row in _open_rows(session, request.user_id)]
    if len(rows) == 1 and _wants_resume(request.message):
        _follow_session(session, rows[0], request.session_id)
        return ServiceResume((ServiceTaskDTO.model_validate(rows[0]),), _frame(rows[0]))
    return ServiceResume(tuple(ServiceTaskDTO.model_validate(row) for row in rows))


def refresh_service_task(session: Session, row: ServiceTask) -> ServiceTask:
    """Copy the latest order version and after-sales status onto the task."""
    if row.order_id is None:
        return row
    order = session.get(Order, row.order_id)
    if order is None or order.user_id != row.user_id:
        return row
    row.order_version_snapshot = order.version
    if row.after_sales_id is not None:
        case = session.get(AfterSales, row.after_sales_id)
        if case is not None:
            application, fulfillment, settlement = stages_for_after_sales(
                case.after_sales_type,
                case.status,
                refunded=case.refund_id is not None,
                application_state=row.application_state,
            )
            goal = after_sales_goal(case.after_sales_type)
            row.application_state = application
            row.fulfillment_state = fulfillment
            row.settlement_state = settlement
            row.goal = goal
            row.item_id = case.item_id
            row.summary = after_sales_summary(goal, case.status)
    session.flush()
    session.refresh(row)
    return row


def task_facts(tasks: list[object]) -> list[dict[str, object]]:
    """Planner-facing task fields. The buyer's own user id stays out of the prompt."""
    kept = (
        "task_id",
        "order_id",
        "item_id",
        "order_version_snapshot",
        "domain",
        "goal",
        "application_state",
        "fulfillment_state",
        "settlement_state",
        "summary",
    )
    facts = []
    for item in tasks:
        if isinstance(item, dict):
            facts.append({key: item[key] for key in kept if key in item})
    return facts


def _open_rows(session: Session, user_id: str) -> list[ServiceTask]:
    rows = session.scalars(select(ServiceTask).where(ServiceTask.user_id == user_id))
    return [row for row in rows if business_still_open(row)]


def _from_notification(
    session: Session, request: ChatRequest, now: datetime | None
) -> ServiceResume:
    note = session.get(TaskNotification, request.wakeup_notification_id)
    if note is None or note.user_id != request.user_id or note.audience != "buyer":
        _audit_wakeup(session, request)
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到可续办的事项。")
    task = session.get(ServiceTask, note.task_id)
    if task is None or task.user_id != request.user_id:
        _audit_wakeup(session, request)
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到可续办的事项。")
    if note.read_at is None and now is not None:
        note.read_at = now
    refreshed = refresh_service_task(session, task)
    _follow_session(session, refreshed, request.session_id)
    shown = ServiceTaskDTO.model_validate(refreshed).model_copy(update={"summary": note.message})
    return ServiceResume((shown,), _frame(refreshed))


def _audit_wakeup(session: Session, request: ChatRequest) -> None:
    record_guardrail_audit(
        session,
        session_id=request.session_id,
        decision=GuardrailDecision(
            layer="input",
            allowed=False,
            rule_id="input.wakeup_notification_ownership",
            violation_type="IDOR",
            latency_ms=0.0,
            fallback_action="safe_template",
        ),
        blocked_content=request.wakeup_notification_id or "",
    )


def _owned_task(session: Session, request: ChatRequest) -> ServiceTask:
    task_id = request.resume_service_task_id
    row = session.get(ServiceTask, task_id) if task_id else None
    if row is not None and row.user_id == request.user_id:
        return row
    record_guardrail_audit(
        session,
        session_id=request.session_id,
        decision=GuardrailDecision(
            layer="input",
            allowed=False,
            rule_id="input.resume_task_ownership",
            violation_type="IDOR",
            latency_ms=0.0,
            fallback_action="safe_template",
        ),
        blocked_content=task_id or "",
    )
    raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到可续办的事项。")


def _follow_session(session: Session, row: ServiceTask, session_id: str) -> None:
    ensure_support_session(session, session_id, row.user_id)
    row.session_id = session_id
    row.conversation_state = "ACTIVE"
    session.flush()


def _wants_resume(message: str) -> bool:
    return any(hint in message for hint in _RESUME_HINTS)


def _frame(row: ServiceTask) -> TaskFrame:
    domain = _DOMAINS.get(row.domain)
    if domain is None or row.order_id is None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "无法续办该事项。")
    return TaskFrame(
        frame_id=row.task_id,
        domain=domain,
        goal=row.goal,
        binding=EntityBinding(
            order_id=row.order_id,
            item_id=row.item_id,
            order_version=row.order_version_snapshot,
            confirmed_by_user=True,
            binding_source="explicit_id",
        ),
        domain_state={"service_task_id": row.task_id},
    )
