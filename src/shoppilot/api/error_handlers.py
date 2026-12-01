from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from shoppilot.contracts.common import ApiErrorResponse
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError

_DOMAIN_STATUS = {
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.INVALID_STATE: 409,
    ErrorCode.ENTITY_BINDING_MISMATCH: 409,
    ErrorCode.IDEMPOTENCY_CONFLICT: 409,
    ErrorCode.VERSION_CONFLICT: 409,
    ErrorCode.INSUFFICIENT_STOCK: 409,
    ErrorCode.FORBIDDEN_ENV: 403,
    ErrorCode.VALIDATION_ERROR: 400,
    ErrorCode.INTERNAL_ERROR: 500,
    ErrorCode.TOOL_NOT_ALLOWED_IN_STATE: 403,
    ErrorCode.LLM_UNAVAILABLE: 503,
    ErrorCode.GUARDRAIL_BLOCKED: 403,
    ErrorCode.OWNERSHIP_LOCKED: 409,
    ErrorCode.FORBIDDEN_ACCESS: 403,
}


def _error(status: int, code: ErrorCode, message: str, detail: str | None = None) -> JSONResponse:
    body = ApiErrorResponse(error_code=code, message=message, detail=detail)
    return JSONResponse(status_code=status, content=body.model_dump(mode="json"))


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ShopPilotDomainError)
    async def domain_error(request: Request, exc: ShopPilotDomainError) -> JSONResponse:
        if exc.error_code == ErrorCode.INTERNAL_ERROR:
            return _error(500, ErrorCode.INTERNAL_ERROR, "Internal server error.")
        if exc.error_code == ErrorCode.GUARDRAIL_BLOCKED:
            return _error(_DOMAIN_STATUS[exc.error_code], exc.error_code, "本次操作未获允许。")
        if exc.error_code == ErrorCode.ENTITY_BINDING_MISMATCH:
            return _error(
                _DOMAIN_STATUS[exc.error_code], exc.error_code, "请重新核对要办理的订单或商品。"
            )
        if exc.error_code == ErrorCode.LLM_UNAVAILABLE:
            return _error(
                _DOMAIN_STATUS[exc.error_code], exc.error_code, "Model service unavailable."
            )
        return _error(_DOMAIN_STATUS[exc.error_code], exc.error_code, exc.message, exc.detail)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}" for issue in exc.errors()]
        return _error(422, ErrorCode.VALIDATION_ERROR, "Invalid request.", "; ".join(details))

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        return _error(500, ErrorCode.INTERNAL_ERROR, "Internal server error.")
