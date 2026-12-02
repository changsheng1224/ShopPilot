"""Human desk queue, claim, reply and decision. Claim does not take the chat turn lock."""

import hmac
from typing import cast

from fastapi import APIRouter, Request
from sqlalchemy import literal_column, select
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import ApiErrorResponse
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.events import TaskNotificationDTO
from shoppilot.contracts.handoff import (
    ClaimSessionRequest,
    DeskQueueItem,
    HandoffPackage,
    HandoffReasonCode,
    HumanDecideRequest,
    HumanDecisionAuditDTO,
    HumanReplyRequest,
    OwnershipState,
    SessionMessageDTO,
    SessionOwnershipDTO,
)
from shoppilot.db.models import (
    HandoffPackageRecord,
    SessionMessage,
    SupportSession,
    TaskNotification,
)
from shoppilot.db.session import SessionLocal
from shoppilot.graphs.runtime import ChatService
from shoppilot.handoff.ownership import append_session_message, claim_session

router = APIRouter()


class DeskDecisionResponse(HumanDecisionAuditDTO):
    reply: str
    ownership_state: OwnershipState


def desk_call_allowed(settings: Settings, header: str | None) -> bool:
    """Offline local, test and eval calls are open until a token or production is configured."""
    token = settings.desk_api_token
    configured = token is not None and bool(token.get_secret_value())
    if settings.env == "prod" or configured:
        return bool(
            configured
            and token is not None
            and header is not None
            and hmac.compare_digest(header.encode(), token.get_secret_value().encode())
        )
    return settings.env in {"local", "test", "eval"}


@router.get(
    "/api/desk/queue",
    response_model_exclude_none=True,
    responses={403: {"model": ApiErrorResponse}},
)
def queue(request: Request) -> list[DeskQueueItem]:
    _authorize(request)
    with _open(request) as session:
        return list_desk_queue(session)


def list_desk_queue(session: Session) -> list[DeskQueueItem]:
    rows = session.scalars(
        select(SupportSession)
        .where(SupportSession.ownership_state.in_(("PENDING_HANDOFF", "HUMAN_OWNED")))
        .order_by(SupportSession.updated_at.desc(), SupportSession.session_id)
    )
    return [_entry(session, row) for row in rows]


@router.post(
    "/api/desk/{session_id}/claim",
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorResponse} for status in (403, 404, 409)},
)
def claim(session_id: str, body: ClaimSessionRequest, request: Request) -> SessionOwnershipDTO:
    _authorize(request)
    with _open(request) as session:
        owned = claim_session(session, session_id, body.human_agent_id, body.expected_version)
        session.commit()
        session.refresh(owned)
        return SessionOwnershipDTO.model_validate(owned)


@router.post(
    "/api/desk/{session_id}/reply",
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorResponse} for status in (403, 404, 409)},
)
def reply(session_id: str, body: HumanReplyRequest, request: Request) -> SessionMessageDTO:
    _authorize(request)
    with _open(request) as session:
        row = _assigned(session, session_id, body.human_agent_id)
        message = append_session_message(
            session, row.session_id, "human_agent", body.human_agent_id, body.message
        )
        session.commit()
        return message


@router.post(
    "/api/desk/{session_id}/decide",
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorResponse} for status in (403, 404, 409, 422)},
)
def decide(session_id: str, body: HumanDecideRequest, request: Request) -> DeskDecisionResponse:
    _authorize(request)
    service: ChatService = request.app.state.chat_service
    audit, chat = service.resume_from_human(session_id, body)
    if chat.ownership_state is None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "裁决后没有处理权状态。")
    return DeskDecisionResponse(
        approval_id=audit.approval_id,
        session_id=audit.session_id,
        handoff_id=audit.handoff_id,
        human_agent_id=audit.human_agent_id,
        decision=audit.decision,
        reason=audit.reason,
        approved_refund_cents=audit.approved_refund_cents,
        created_at=audit.created_at,
        reply=chat.reply,
        ownership_state=chat.ownership_state,
    )


def _authorize(request: Request) -> None:
    settings: Settings = request.app.state.settings
    if not desk_call_allowed(settings, request.headers.get("X-ShopPilot-Desk-Token")):
        raise ShopPilotDomainError(ErrorCode.FORBIDDEN_ACCESS, "坐席凭证无效。")


def _open(request: Request) -> Session:
    engine = request.app.state.db_engine
    return SessionLocal(bind=engine)


def _assigned(session: Session, session_id: str, human_agent_id: str) -> SupportSession:
    row = session.get(SupportSession, session_id)
    if row is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Session not found.")
    if row.ownership_state != "HUMAN_OWNED" or row.assigned_human_id != human_agent_id:
        raise ShopPilotDomainError(ErrorCode.FORBIDDEN_ACCESS, "只有当前坐席可以回复。")
    return row


def latest_package(session: Session, session_id: str) -> HandoffPackageRecord | None:
    return session.scalar(
        select(HandoffPackageRecord)
        .where(HandoffPackageRecord.session_id == session_id)
        .order_by(HandoffPackageRecord.created_at.desc(), HandoffPackageRecord.handoff_id.desc())
        .limit(1)
    )


def session_messages(session: Session, session_id: str) -> tuple[SessionMessageDTO, ...]:
    # Existing SQLite rows may share a second-resolution timestamp and have random UUIDs.
    tie_breaker = (
        literal_column("session_messages.rowid")
        if session.get_bind().dialect.name == "sqlite"
        else SessionMessage.message_id
    )
    messages = session.scalars(
        select(SessionMessage)
        .where(SessionMessage.session_id == session_id)
        .order_by(SessionMessage.created_at, tie_breaker)
    ).all()
    return tuple(SessionMessageDTO.model_validate(message) for message in messages)


def _entry(session: Session, row: SupportSession) -> DeskQueueItem:
    package = latest_package(session, row.session_id)
    notes = session.scalars(
        select(TaskNotification).where(
            TaskNotification.session_id == row.session_id,
            TaskNotification.audience == "human_desk",
            TaskNotification.read_at.is_(None),
        )
    ).all()
    reason = row.handoff_reason_code
    return DeskQueueItem(
        session_id=row.session_id,
        user_id=row.user_id,
        ownership_state=cast(OwnershipState, row.ownership_state),
        assigned_human_id=row.assigned_human_id,
        ownership_version=row.ownership_version,
        handoff_reason_code=cast(HandoffReasonCode, reason) if reason is not None else None,
        updated_at=row.updated_at,
        handoff=None if package is None else HandoffPackage.model_validate(package.package_json),
        messages=session_messages(session, row.session_id),
        unread_notifications=tuple(TaskNotificationDTO.model_validate(note) for note in notes),
    )
