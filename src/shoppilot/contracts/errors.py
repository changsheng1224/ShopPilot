"""Errors shared by business services and their callers."""

from enum import StrEnum


class ErrorCode(StrEnum):
    NOT_FOUND = "NOT_FOUND"
    ENTITY_BINDING_MISMATCH = "ENTITY_BINDING_MISMATCH"
    INVALID_STATE = "INVALID_STATE"
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"
    VERSION_CONFLICT = "VERSION_CONFLICT"
    INSUFFICIENT_STOCK = "INSUFFICIENT_STOCK"
    FORBIDDEN_ENV = "FORBIDDEN_ENV"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    TOOL_NOT_ALLOWED_IN_STATE = "TOOL_NOT_ALLOWED_IN_STATE"
    GUARDRAIL_BLOCKED = "GUARDRAIL_BLOCKED"
    OWNERSHIP_LOCKED = "OWNERSHIP_LOCKED"
    FORBIDDEN_ACCESS = "FORBIDDEN_ACCESS"
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ShopPilotDomainError(Exception):
    def __init__(self, error_code: ErrorCode, message: str, detail: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.detail = detail
