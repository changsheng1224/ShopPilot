"""Synchronous chat turns run in FastAPI's worker pool."""

from fastapi import APIRouter, Request

from shoppilot.contracts.common import ApiErrorResponse
from shoppilot.contracts.fsm import ChatRequest, ChatResponse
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
