"""Synchronous chat turns run in FastAPI's worker pool."""

from contextlib import nullcontext
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from shoppilot.api.demo import DemoRouting
from shoppilot.api.routes.agent_desk import latest_package, session_messages
from shoppilot.contracts.common import ApiErrorResponse, Identifier, ReadModel
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatRequest, ChatResponse
from shoppilot.contracts.handoff import OwnershipState, SessionOwnershipDTO
from shoppilot.contracts.workbench import SessionMessagesResponse
from shoppilot.db.models import SupportSession
from shoppilot.db.session import get_db_session
from shoppilot.graphs.runtime import ChatService

router = APIRouter()


@router.post(
    "/api/chat",
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorResponse} for status in (400, 404, 409, 422, 503)},
)
def chat(body: ChatRequest, request: Request, debug_fsm: bool = False) -> ChatResponse:
    service: ChatService = request.app.state.chat_service
    demo: DemoRouting | None = request.app.state.demo_routes
    with demo.turn(body) if demo is not None else nullcontext():
        return service.chat(body, debug_fsm=debug_fsm)


@router.get("/api/chat/{session_id}/messages", responses={404: {"model": ApiErrorResponse}})
def messages(
    session_id: Identifier,
    user_id: Identifier,
    session: Annotated[Session, Depends(get_db_session)],
) -> SessionMessagesResponse:
    owner = session.get(SupportSession, session_id)
    if owner is None:
        return SessionMessagesResponse(
            session_id=session_id, user_id=user_id, ownership_state="AI_ACTIVE", ownership_version=1
        )
    if owner.user_id != user_id:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
    package = latest_package(session, session_id)
    return SessionMessagesResponse(
        session_id=session_id,
        user_id=user_id,
        ownership_state=cast(OwnershipState, owner.ownership_state),
        ownership_version=owner.ownership_version,
        assigned_human_id=owner.assigned_human_id,
        handoff_id=package.handoff_id if package else None,
        messages=session_messages(session, session_id),
    )


class CloseChatRequest(ReadModel):
    user_id: Identifier


@router.post(
    "/api/chat/{session_id}/close",
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorResponse} for status in (404, 409, 422)},
)
def close_chat(session_id: str, body: CloseChatRequest, request: Request) -> SessionOwnershipDTO:
    service: ChatService = request.app.state.chat_service
    return service.close_session(session_id, body.user_id)
