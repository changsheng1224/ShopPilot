"""Synchronous chat turns run in FastAPI's worker pool."""

from fastapi import APIRouter, Request

from shoppilot.contracts.common import ApiErrorResponse, Identifier, ReadModel
from shoppilot.contracts.fsm import ChatRequest, ChatResponse
from shoppilot.contracts.handoff import SessionOwnershipDTO
from shoppilot.graphs.runtime import ChatService

router = APIRouter()


@router.post(
    "/api/chat",
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorResponse} for status in (400, 404, 409, 422, 503)},
)
def chat(body: ChatRequest, request: Request, debug_fsm: bool = False) -> ChatResponse:
    service: ChatService = request.app.state.chat_service
    return service.chat(body, debug_fsm=debug_fsm)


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
