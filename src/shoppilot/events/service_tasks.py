"""Map authoritative after-sales and dispute rows onto four-stage service tasks."""

from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.events import ServiceTaskDTO
from shoppilot.db.models import ServiceTask, SupportSession

_AFTER_SALES_STAGES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("RETURN_REFUND", "APPLIED"): ("APPLIED", "RETURNING", "PENDING"),
    ("RETURN_REFUND", "APPROVED"): ("APPLIED", "RETURNING", "PENDING"),
    ("RETURN_REFUND", "RETURNING"): ("APPLIED", "RETURNING", "PENDING"),
    ("RETURN_REFUND", "RECEIVED"): ("APPLIED", "RECEIVED", "PENDING"),
    ("RETURN_REFUND", "REFUNDED"): ("APPLIED", "COMPLETED", "CREDITED"),
    ("REFUND_ONLY", "APPLIED"): ("APPLIED", "NONE", "PENDING"),
    ("REFUND_ONLY", "APPROVED"): ("APPLIED", "NONE", "PENDING"),
    ("REFUND_ONLY", "REFUNDED"): ("APPLIED", "COMPLETED", "CREDITED"),
    ("EXCHANGE", "APPLIED"): ("APPLIED", "RETURNING", "NONE"),
    ("EXCHANGE", "APPROVED"): ("APPLIED", "RETURNING", "NONE"),
    ("EXCHANGE", "RETURNING"): ("APPLIED", "RETURNING", "NONE"),
    ("EXCHANGE", "RECEIVED"): ("APPLIED", "RECEIVED", "NONE"),
}
_GOALS = {"RETURN_REFUND": "退货退款", "REFUND_ONLY": "仅退款", "EXCHANGE": "换货"}
_STATUS_LABEL = {
    "APPLIED": "已受理",
    "APPROVED": "已同意",
    "RETURNING": "待寄回",
    "RECEIVED": "已签收",
    "REFUNDED": "已退款",
    "REJECTED": "已拒绝",
    "CLOSED": "已完成",
}


def stages_for_after_sales(
    after_sales_type: str,
    status: str,
    *,
    refunded: bool = False,
    application_state: str | None = None,
) -> tuple[str, str, str]:
    """Return application, fulfillment and settlement for one authoritative after-sales row."""
    if status == "REJECTED" or (status == "CLOSED" and application_state == "REJECTED"):
        return ("REJECTED", "NONE", "NONE")
    if status == "CLOSED":
        # The after-sales machine archives every case to CLOSED. Exchange completion
        # has no cash movement. A credited return or refund stays credited; a withdrawal does not.
        settlement = "CREDITED" if refunded and after_sales_type != "EXCHANGE" else "NONE"
        return ("APPLIED", "COMPLETED", settlement)
    found = _AFTER_SALES_STAGES.get((after_sales_type, status))
    if found is None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "无法映射售后阶段。")
    return found


def upsert_service_task_from_mutation(
    session: Session,
    *,
    user_id: str,
    order_id: str,
    order_version: int,
    domain: str,
    goal: str,
    application_state: str,
    fulfillment_state: str,
    settlement_state: str,
    summary: str,
    item_id: str | None = None,
    after_sales_id: str | None = None,
    ticket_id: str | None = None,
    support_session_id: str | None = None,
) -> ServiceTask:
    """Create or refresh the task that mirrors one after-sales request or dispute ticket."""
    if support_session_id is not None:
        ensure_support_session(session, support_session_id, user_id)
    row = _matching_task(session, after_sales_id=after_sales_id, ticket_id=ticket_id)
    if row is None:
        row = ServiceTask(
            task_id=uuid4().hex,
            user_id=user_id,
            session_id=support_session_id,
            order_id=order_id,
            item_id=item_id,
            after_sales_id=after_sales_id,
            ticket_id=ticket_id,
            domain=domain,
            goal=goal,
            conversation_state="ACTIVE",
            application_state=application_state,
            fulfillment_state=fulfillment_state,
            settlement_state=settlement_state,
            order_version_snapshot=order_version,
            summary=summary,
        )
        session.add(row)
    else:
        row.order_version_snapshot = order_version
        row.application_state = application_state
        row.fulfillment_state = fulfillment_state
        row.settlement_state = settlement_state
        row.summary = summary
        row.goal = goal
        if item_id is not None:
            row.item_id = item_id
        if support_session_id is not None:
            row.session_id = support_session_id
    session.flush()
    session.refresh(row)
    return row


def close_conversation_tasks(session: Session, session_id: str) -> None:
    """Close the dialogue stage and leave fulfillment and settlement untouched."""
    rows = session.scalars(select(ServiceTask).where(ServiceTask.session_id == session_id))
    for row in rows:
        row.conversation_state = "CLOSED"
    session.flush()


def list_open_service_tasks_for_user(session: Session, user_id: str) -> list[ServiceTaskDTO]:
    """Return this buyer's tasks whose business stages are not finished."""
    rows = session.scalars(
        select(ServiceTask)
        .where(ServiceTask.user_id == user_id)
        .order_by(ServiceTask.updated_at.desc(), ServiceTask.task_id.desc())
    )
    return [ServiceTaskDTO.model_validate(row) for row in rows if business_still_open(row)]


def after_sales_goal(after_sales_type: str) -> str:
    goal = _GOALS.get(after_sales_type)
    if goal is None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "无法映射售后阶段。")
    return goal


def after_sales_summary(goal: str, status: str) -> str:
    return f"{goal}{_STATUS_LABEL.get(status, status)}"


def record_after_sales_task(
    session: Session,
    *,
    user_id: str,
    order_id: str,
    item_id: str,
    after_sales_id: str,
    after_sales_type: str,
    status: str,
    order_version: int,
    support_session_id: str | None = None,
    refunded: bool = False,
) -> ServiceTask:
    goal = after_sales_goal(after_sales_type)
    existing = _matching_task(session, after_sales_id=after_sales_id, ticket_id=None)
    application, fulfillment, settlement = stages_for_after_sales(
        after_sales_type,
        status,
        refunded=refunded,
        application_state=None if existing is None else existing.application_state,
    )
    return upsert_service_task_from_mutation(
        session,
        user_id=user_id,
        order_id=order_id,
        order_version=order_version,
        domain="after_sales",
        goal=goal,
        application_state=application,
        fulfillment_state=fulfillment,
        settlement_state=settlement,
        summary=after_sales_summary(goal, status),
        item_id=item_id,
        after_sales_id=after_sales_id,
        support_session_id=support_session_id,
    )


def record_dispute_task(
    session: Session,
    *,
    user_id: str,
    order_id: str,
    ticket_id: str,
    category: str,
    order_version: int,
    support_session_id: str | None = None,
) -> ServiceTask:
    goal = "催发货" if category == "expedite_shipment" else "争议处理"
    return upsert_service_task_from_mutation(
        session,
        user_id=user_id,
        order_id=order_id,
        order_version=order_version,
        domain="dispute",
        goal=goal,
        application_state="APPLIED",
        fulfillment_state="NONE",
        settlement_state="NONE",
        summary=f"{goal}已登记",
        ticket_id=ticket_id,
        support_session_id=support_session_id,
    )


def business_still_open(row: ServiceTask) -> bool:
    if row.application_state == "REJECTED":
        return False
    return not (
        row.fulfillment_state == "COMPLETED" and row.settlement_state in {"NONE", "CREDITED"}
    )


def _matching_task(
    session: Session, *, after_sales_id: str | None, ticket_id: str | None
) -> ServiceTask | None:
    if after_sales_id is not None:
        return session.scalar(
            select(ServiceTask).where(ServiceTask.after_sales_id == after_sales_id)
        )
    if ticket_id is not None:
        return session.scalar(select(ServiceTask).where(ServiceTask.ticket_id == ticket_id))
    return None


def ensure_support_session(session: Session, session_id: str, user_id: str) -> None:
    row = session.get(SupportSession, session_id)
    if row is None:
        session.add(
            SupportSession(
                session_id=session_id,
                user_id=user_id,
                ownership_state="AI_ACTIVE",
                ownership_version=1,
                consecutive_clarify_count=0,
                sentiment_escalation_turns=0,
            )
        )
        session.flush()
        return
    if row.user_id != user_id:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Session not found.")
