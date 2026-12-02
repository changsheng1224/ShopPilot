"""Idempotent business events and the buyer's progress notifications."""

import hmac
from datetime import UTC, datetime

from fastapi import APIRouter, Request
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import ApiErrorResponse
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.events import (
    BusinessEventRequest,
    BusinessEventResult,
    TaskNotificationDTO,
)
from shoppilot.db.session import SessionLocal
from shoppilot.events.lifecycle import consume_business_event, list_buyer_notifications

router = APIRouter()


def event_call_allowed(settings: Settings, header: str | None) -> bool:
    """Offline local, test and eval calls are open until a token or production is configured."""
    token = settings.events_api_token
    configured = token is not None and bool(token.get_secret_value())
    if settings.env == "prod" or configured:
        return bool(
            configured
            and token is not None
            and header is not None
            and hmac.compare_digest(header.encode(), token.get_secret_value().encode())
        )
    return settings.env in {"local", "test", "eval"}


@router.post(
    "/api/events/business",
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorResponse} for status in (403, 404, 409, 422)},
)
def publish_event(body: BusinessEventRequest, request: Request) -> BusinessEventResult:
    _authorize(request)
    with _open(request) as session:
        return consume_business_event(session, body, now=_now(request))


@router.get(
    "/api/events/notifications/{user_id}",
    response_model_exclude_none=True,
    responses={status: {"model": ApiErrorResponse} for status in (403, 422)},
)
def notifications(user_id: str, request: Request) -> list[TaskNotificationDTO]:
    _authorize(request)
    with _open(request) as session:
        return [
            TaskNotificationDTO.model_validate(row)
            for row in list_buyer_notifications(session, user_id)
        ]


def _authorize(request: Request) -> None:
    settings: Settings = request.app.state.settings
    if not event_call_allowed(settings, request.headers.get("X-ShopPilot-Event-Token")):
        raise ShopPilotDomainError(ErrorCode.FORBIDDEN_ACCESS, "事件凭证无效。")


def _open(request: Request) -> Session:
    return SessionLocal(bind=request.app.state.db_engine)


def _now(request: Request) -> datetime:
    clock = getattr(request.app.state, "scenario_now", None)
    if isinstance(clock, datetime):
        return clock
    service_clock = getattr(request.app.state.chat_service.supervisor, "clock", None)
    if callable(service_clock):
        current = service_clock()
        if isinstance(current, datetime):
            return current
    return datetime.now(UTC)
