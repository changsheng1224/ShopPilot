"""Authoritative session ownership transitions."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from sqlalchemy.orm import Session

from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.handoff import (
    HandoffReasonCode,
    MessageSender,
    OwnershipState,
    SessionMessageDTO,
    SessionOwnershipDTO,
)
from shoppilot.db.models import SessionMessage, SupportSession
from shoppilot.events.service_tasks import close_conversation_tasks
from shoppilot.services.locking import update_session_ownership

type SessionActor = Literal["buyer", "human_agent"]


def ensure_session(session: Session, session_id: str, user_id: str) -> SupportSession:
    """Return the buyer's session. Callers must already have checked identity and entry."""
    row = session.get(SupportSession, session_id)
    if row is None:
        row = SupportSession(
            session_id=session_id,
            user_id=user_id,
            ownership_state="AI_ACTIVE",
            ownership_version=1,
            consecutive_clarify_count=0,
            sentiment_escalation_turns=0,
        )
        session.add(row)
        session.flush()
        return row
    if row.user_id != user_id:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Session not found.")
    return row


def transition_to_pending_handoff(
    session: Session, session_id: str, reason_code: HandoffReasonCode
) -> SupportSession:
    row = _required(session, session_id)
    if row.ownership_state == "PENDING_HANDOFF":
        return row
    if row.ownership_state != "AI_ACTIVE":
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Only an AI session can be handed off.")
    version = update_session_ownership(
        session,
        session_id,
        expected_state="AI_ACTIVE",
        expected_version=row.ownership_version,
        ownership_state="PENDING_HANDOFF",
        handoff_reason_code=reason_code,
    )
    if version is None:
        current = _required(session, session_id)
        if current.ownership_state == "PENDING_HANDOFF":
            return current
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Only an AI session can be handed off.")
    return _required(session, session_id)


def claim_session(
    session: Session, session_id: str, human_agent_id: str, expected_version: int
) -> SupportSession:
    if type(expected_version) is not int or expected_version < 1:
        raise ShopPilotDomainError(
            ErrorCode.VALIDATION_ERROR, "Expected a positive integer version."
        )
    version = update_session_ownership(
        session,
        session_id,
        expected_state="PENDING_HANDOFF",
        expected_version=expected_version,
        ownership_state="HUMAN_OWNED",
        assigned_human_id=human_agent_id,
    )
    if version is not None:
        return _required(session, session_id)
    row = session.get(SupportSession, session_id, populate_existing=True)
    if row is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Session not found.")
    if row.ownership_version != expected_version or row.ownership_state == "HUMAN_OWNED":
        raise ShopPilotDomainError(ErrorCode.VERSION_CONFLICT, "The stored version has changed.")
    raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Only a pending handoff can be claimed.")


def release_to_ai(session: Session, session_id: str, human_agent_id: str) -> SupportSession:
    row = _required(session, session_id)
    if row.ownership_state != "HUMAN_OWNED":
        raise ShopPilotDomainError(
            ErrorCode.INVALID_STATE, "Only a human-owned session can return."
        )
    if row.assigned_human_id != human_agent_id:
        raise ShopPilotDomainError(
            ErrorCode.FORBIDDEN_ACCESS, "Only the assigned agent can return."
        )
    version = update_session_ownership(
        session,
        session_id,
        expected_state="HUMAN_OWNED",
        expected_version=row.ownership_version,
        ownership_state="AI_ACTIVE",
        assigned_human_id=None,
        clear_assignee=True,
    )
    if version is None:
        raise ShopPilotDomainError(ErrorCode.VERSION_CONFLICT, "The stored version has changed.")
    released = _required(session, session_id)
    released.consecutive_clarify_count = 0
    released.sentiment_escalation_turns = 0
    released.handoff_reason_code = None
    session.flush()
    return released


def resolve_session(
    session: Session, session_id: str, actor_type: SessionActor, actor_id: str
) -> SupportSession:
    row = _required(session, session_id)
    _assert_can_resolve(row, actor_type, actor_id)
    version = update_session_ownership(
        session,
        session_id,
        expected_state=row.ownership_state,
        expected_version=row.ownership_version,
        ownership_state="RESOLVED",
    )
    if version is None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "The session can no longer be closed.")
    close_conversation_tasks(session, session_id)
    return _required(session, session_id)


def append_session_message(
    session: Session, session_id: str, sender: MessageSender, sender_id: str, content: str
) -> SessionMessageDTO:
    _required(session, session_id)
    message = SessionMessage(
        message_id=uuid4().hex,
        created_at=datetime.now(UTC),
        session_id=session_id,
        sender=sender,
        sender_id=sender_id,
        content=content,
    )
    session.add(message)
    session.flush()
    return SessionMessageDTO(
        message_id=message.message_id,
        session_id=session_id,
        sender=sender,
        sender_id=sender_id,
        content=content,
        created_at=message.created_at,
    )


def require_ai_active(session: Session, session_id: str) -> SupportSession:
    row = _required(session, session_id)
    if row.ownership_state != "AI_ACTIVE":
        raise ShopPilotDomainError(ErrorCode.OWNERSHIP_LOCKED, "The session is not handled by AI.")
    return row


def ownership_snapshot(row: SupportSession) -> SessionOwnershipDTO:
    state: OwnershipState = _state(row.ownership_state)
    reason = row.handoff_reason_code
    return SessionOwnershipDTO(
        session_id=row.session_id,
        user_id=row.user_id,
        ownership_state=state,
        assigned_human_id=row.assigned_human_id,
        ownership_version=row.ownership_version,
        handoff_reason_code=reason if _is_reason(reason) else None,
        updated_at=row.updated_at,
    )


def _required(session: Session, session_id: str) -> SupportSession:
    row = session.get(SupportSession, session_id, populate_existing=True)
    if row is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Session not found.")
    return row


def _assert_can_resolve(row: SupportSession, actor_type: SessionActor, actor_id: str) -> None:
    buyer_closes = (
        actor_type == "buyer" and row.ownership_state == "AI_ACTIVE" and actor_id == row.user_id
    )
    agent_closes = (
        actor_type == "human_agent"
        and row.ownership_state == "HUMAN_OWNED"
        and actor_id == row.assigned_human_id
    )
    if buyer_closes or agent_closes:
        return
    if row.ownership_state in ("AI_ACTIVE", "HUMAN_OWNED"):
        raise ShopPilotDomainError(
            ErrorCode.FORBIDDEN_ACCESS, "This actor cannot close the session."
        )
    raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "This session cannot be closed.")


def _state(value: str) -> OwnershipState:
    states: dict[str, OwnershipState] = {
        "AI_ACTIVE": "AI_ACTIVE",
        "PENDING_HANDOFF": "PENDING_HANDOFF",
        "HUMAN_OWNED": "HUMAN_OWNED",
        "RESOLVED": "RESOLVED",
    }
    found = states.get(value)
    if found is None:
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "Unknown ownership state.")
    return found


def _is_reason(value: str | None) -> bool:
    return value in (
        "NEGATIVE_SENTIMENT",
        "AMOUNT_EXCEEDED",
        "DISPUTE_ARBITRATION",
        "REPEATED_FAILURE",
    )
