"""Consume one business event, then project the service task and a single notification."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.dto import AfterSalesDTO, AfterSalesStatus
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.events import (
    BusinessEventRequest,
    BusinessEventResult,
    ServiceTaskDTO,
    TaskNotificationDTO,
)
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.db.models import (
    AfterSales,
    BusinessEventRecord,
    IdempotencyRecord,
    Order,
    ServiceTask,
    Shipment,
    SupportSession,
    TaskNotification,
)
from shoppilot.events.service_tasks import record_after_sales_task
from shoppilot.guardrails.output_rules import inspect_output_rules
from shoppilot.services.idempotency import execute_idempotent
from shoppilot.services.mutations import advance_after_sales_status

_DESK_STATES = ("HUMAN_OWNED", "PENDING_HANDOFF")
_ANOMALY = {"delayed": "延误", "lost": "丢失", "damaged": "破损"}


def consume_business_event(
    session: Session, event: BusinessEventRequest, *, now: datetime
) -> BusinessEventResult:
    """Apply one event idempotently, then commit its task projection and notification together."""
    stored = session.get(BusinessEventRecord, event.event_id)
    if stored is not None:
        if not _same_event(stored, event):
            raise ShopPilotDomainError(
                ErrorCode.IDEMPOTENCY_CONFLICT, "同一事件编号已对应不同内容。"
            )
        return _replay(session, stored)
    receipt = _apply_authoritative(session, event)
    try:
        task, note = _project(session, event, now, receipt)
        session.commit()
    except BaseException:
        session.rollback()
        raise
    return _result(event.event_id, replayed=False, task=task, note=note)


def list_buyer_notifications(session: Session, user_id: str) -> list[TaskNotification]:
    """Return this buyer's progress notices, newest first."""
    rows = session.scalars(
        select(TaskNotification)
        .where(TaskNotification.user_id == user_id, TaskNotification.audience == "buyer")
        .order_by(TaskNotification.created_at.desc(), TaskNotification.notification_id.desc())
    )
    return list(rows)


def _apply_authoritative(session: Session, event: BusinessEventRequest) -> MutationResult:
    if event.event_type == "LOGISTICS_EXCEPTION":
        return _apply_shipment(session, event)
    return _apply_after_sales(session, event)


def _apply_shipment(session: Session, event: BusinessEventRequest) -> MutationResult:
    tracking_no = event.tracking_no
    order_id = event.order_id
    anomaly = event.anomaly
    if tracking_no is None or order_id is None or anomaly is None:
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "物流事件缺少运单信息。")
    shipment = session.get(Shipment, tracking_no)
    if shipment is None or shipment.order_id != order_id:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到对应运单。")
    key = f"event:{event.event_id}:shipment"

    def action() -> MutationResult:
        current = session.get(Shipment, tracking_no, populate_existing=True)
        if current is None or current.order_id != order_id:
            raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到对应运单。")
        current.anomaly = anomaly
        session.flush()
        return MutationResult(
            ok=True,
            idempotency_key=key,
            replayed=False,
            entity_type="shipment",
            entity_id=tracking_no,
        )

    return execute_idempotent(
        session,
        idempotency_key=key,
        operation="apply_shipment_anomaly",
        payload={"order_id": order_id, "tracking_no": tracking_no, "anomaly": anomaly},
        action=action,
    )


def _apply_after_sales(session: Session, event: BusinessEventRequest) -> MutationResult:
    if event.after_sales_id is None:
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "售后事件缺少售后单。")
    case = session.get(AfterSales, event.after_sales_id)
    if case is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到售后单。")
    if event.order_id is not None and event.order_id != case.order_id:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "事件订单与售后单不一致。")
    if event.event_type == "REFUND_CREDITED" and event.refund_cents != case.refund_cents:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "到账金额与售后单不一致。")
    key = f"event:{event.event_id}:after_sales"
    recorded = _recorded_version(session, key)
    # A committed receipt is replayed even though the case has already left the prior status.
    if recorded is None:
        target = _target_status(case, event.event_type)
        expected = case.version
    else:
        target = _written_status(event.event_type)
        expected = recorded
    return advance_after_sales_status(
        session,
        idempotency_key=key,
        after_sales_id=case.after_sales_id,
        expected_version=expected,
        target_status=target,
    )


def _target_status(case: AfterSales, event_type: str) -> AfterSalesStatus:
    if event_type == "MERCHANT_APPROVED" and case.status == "APPLIED":
        return "APPROVED"
    if event_type == "RETURN_PARCEL_SIGNED" and case.status == "RETURNING":
        return "RECEIVED"
    if event_type == "REFUND_CREDITED" and _refund_ready(case):
        return "REFUNDED"
    raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "当前售后状态不能接收该事件。")


def _refund_ready(case: AfterSales) -> bool:
    expected = {"REFUND_ONLY": "APPROVED", "RETURN_REFUND": "RECEIVED"}.get(case.after_sales_type)
    return expected is not None and case.status == expected


def _written_status(event_type: str) -> AfterSalesStatus:
    if event_type == "MERCHANT_APPROVED":
        return "APPROVED"
    if event_type == "RETURN_PARCEL_SIGNED":
        return "RECEIVED"
    if event_type == "REFUND_CREDITED":
        return "REFUNDED"
    raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "该事件不推进售后状态。")


def _recorded_version(session: Session, key: str) -> int | None:
    row = session.get(IdempotencyRecord, (key, "advance_after_sales_status"))
    snapshot = row.response_snapshot_json if row is not None else None
    version = snapshot.get("new_version") if isinstance(snapshot, dict) else None
    if type(version) is int and version > 1:
        return version - 1
    return None


def _project(
    session: Session, event: BusinessEventRequest, now: datetime, receipt: MutationResult
) -> tuple[ServiceTask, TaskNotification]:
    session.add(_event_row(event))
    session.flush()
    task = _ensure_task(session, event)
    audience, session_id = _audience(session, task)
    note = _insert_notification(
        session,
        event=event,
        task=task,
        audience=audience,
        session_id=session_id,
        now=now,
        receipt=receipt,
    )
    return task, note


def _event_row(event: BusinessEventRequest) -> BusinessEventRecord:
    return BusinessEventRecord(
        event_id=event.event_id,
        event_type=event.event_type,
        occurred_at=event.occurred_at,
        order_id=event.order_id,
        after_sales_id=event.after_sales_id,
        tracking_no=event.tracking_no,
        anomaly=event.anomaly,
        refund_cents=event.refund_cents,
        detail=event.detail,
    )


def _ensure_task(session: Session, event: BusinessEventRequest) -> ServiceTask:
    if event.event_type == "LOGISTICS_EXCEPTION":
        return _ensure_logistics_task(session, event)
    case = session.get(AfterSales, event.after_sales_id or "")
    if case is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到售后单。")
    row = session.scalar(
        select(ServiceTask).where(ServiceTask.after_sales_id == case.after_sales_id)
    )
    if row is not None:
        return row
    order = session.get(Order, case.order_id)
    if order is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到订单。")
    return record_after_sales_task(
        session,
        user_id=order.user_id,
        order_id=case.order_id,
        item_id=case.item_id,
        after_sales_id=case.after_sales_id,
        after_sales_type=case.after_sales_type,
        status=case.status,
        order_version=order.version,
        refunded=case.refund_id is not None,
    )


def _ensure_logistics_task(session: Session, event: BusinessEventRequest) -> ServiceTask:
    order = session.get(Order, event.order_id or "")
    if order is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到订单。")
    row = session.scalar(
        select(ServiceTask).where(
            ServiceTask.order_id == order.order_id,
            ServiceTask.after_sales_id.is_(None),
            ServiceTask.domain == "order",
        )
    )
    summary = f"物流{_ANOMALY.get(event.anomaly or '', '异常')}"
    if row is None:
        row = ServiceTask(
            task_id=uuid4().hex,
            user_id=order.user_id,
            order_id=order.order_id,
            domain="order",
            goal="物流异常",
            conversation_state="ACTIVE",
            application_state="NOT_APPLIED",
            fulfillment_state="EXCEPTION",
            settlement_state="NONE",
            order_version_snapshot=order.version,
            summary=summary,
        )
        session.add(row)
    else:
        row.fulfillment_state = "EXCEPTION"
        row.order_version_snapshot = order.version
        row.summary = summary
    session.flush()
    return row


def _audience(session: Session, task: ServiceTask) -> tuple[str, str | None]:
    desk = _desk_session(session, task)
    if desk is None:
        return "buyer", task.session_id
    return "human_desk", desk.session_id


def _desk_session(session: Session, task: ServiceTask) -> SupportSession | None:
    if task.session_id is not None:
        bound = session.get(SupportSession, task.session_id)
        if bound is not None and bound.ownership_state in _DESK_STATES:
            return bound
    return session.scalar(
        select(SupportSession)
        .where(
            SupportSession.user_id == task.user_id,
            SupportSession.ownership_state.in_(_DESK_STATES),
        )
        .order_by(SupportSession.updated_at.desc(), SupportSession.session_id.desc())
        .limit(1)
    )


def _insert_notification(
    session: Session,
    *,
    event: BusinessEventRequest,
    task: ServiceTask,
    audience: str,
    session_id: str | None,
    now: datetime,
    receipt: MutationResult,
) -> TaskNotification:
    case = session.get(AfterSales, task.after_sales_id) if task.after_sales_id else None
    message = _message(event, case, receipt)
    note = TaskNotification(
        notification_id=uuid4().hex,
        event_id=event.event_id,
        task_id=task.task_id,
        session_id=session_id,
        user_id=task.user_id,
        audience=audience,
        message=message,
        created_at=now,
    )
    session.add(note)
    session.flush()
    return note


def _message(event: BusinessEventRequest, case: AfterSales | None, receipt: MutationResult) -> str:
    facts = OutputFactContext(fsm_state="INIT")
    if event.event_type == "LOGISTICS_EXCEPTION":
        text = f"订单物流更新为{_ANOMALY.get(event.anomaly or '', '异常')}，请查看最新进度。"
    elif event.event_type == "MERCHANT_APPROVED":
        text = "商家已同意本次售后，请按指引继续办理。"
    else:
        if case is None:
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "进度通知缺少权威售后单。")
        claim = AfterSalesDTO.model_validate(case)
        facts = OutputFactContext(
            fsm_state="SETTLED",
            intent=claim.after_sales_type,
            after_sales=claim,
            mutation_receipt=receipt,
        )
        yuan = f"{claim.refund_cents // 100}.{claim.refund_cents % 100:02d}"
        if event.event_type == "RETURN_PARCEL_SIGNED":
            text = f"您的退货包裹仓库已签收，退款 {yuan} 元预计原路退回。"
        else:
            text = f"退款 {yuan} 元已到账。"
    finding = inspect_output_rules(text, facts)
    if finding is not None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "进度通知未通过输出校验。")
    return text


def _replay(session: Session, stored: BusinessEventRecord) -> BusinessEventResult:
    note = session.scalar(
        select(TaskNotification).where(TaskNotification.event_id == stored.event_id)
    )
    task = session.get(ServiceTask, note.task_id) if note is not None else None
    return _result(stored.event_id, replayed=True, task=task, note=note)


def _result(
    event_id: str, *, replayed: bool, task: ServiceTask | None, note: TaskNotification | None
) -> BusinessEventResult:
    return BusinessEventResult(
        event_id=event_id,
        replayed=replayed,
        service_task=None if task is None else ServiceTaskDTO.model_validate(task),
        notification=None if note is None else TaskNotificationDTO.model_validate(note),
    )


def _same_event(stored: BusinessEventRecord, event: BusinessEventRequest) -> bool:
    return (
        stored.event_type == event.event_type
        and _same_instant(stored.occurred_at, event.occurred_at)
        and stored.order_id == event.order_id
        and stored.after_sales_id == event.after_sales_id
        and stored.tracking_no == event.tracking_no
        and stored.anomaly == event.anomaly
        and stored.refund_cents == event.refund_cents
        and stored.detail == event.detail
    )


def _same_instant(stored: datetime, incoming: datetime) -> bool:
    left = stored if stored.tzinfo is not None else stored.replace(tzinfo=UTC)
    right = incoming if incoming.tzinfo is not None else incoming.replace(tzinfo=UTC)
    return left == right
