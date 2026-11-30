from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, StringConstraints

from shoppilot.contracts.errors import ErrorCode

# IDs and keys are opaque. Preserve their spelling when comparing or replaying requests.
type Identifier = Annotated[StrictStr, StringConstraints(min_length=1, pattern=r"\S")]
type Cents = Annotated[StrictInt, Field(ge=0)]


class ReadModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)


class MutationResult(ReadModel):
    ok: bool
    idempotency_key: Identifier
    replayed: bool
    entity_type: str
    entity_id: Identifier
    new_version: int | None = None
    error_code: ErrorCode | None = None
    detail: str | None = None


class ApiErrorResponse(ReadModel):
    error_code: ErrorCode
    message: str
    detail: str | None = None
