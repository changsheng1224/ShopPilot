from typing import Annotated, Literal

from alembic.migration import MigrationContext
from fastapi import APIRouter, Depends, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from shoppilot.contracts.common import ReadModel
from shoppilot.db.session import get_db_session

router = APIRouter()


class HealthStatus(ReadModel):
    status: Literal["ok", "unmigrated", "unavailable"]
    db_connected: bool
    schema_version: str | None


@router.get("/health", responses={503: {"model": HealthStatus}})
def health(
    response: Response, session: Annotated[Session, Depends(get_db_session)]
) -> HealthStatus:
    try:
        connection = session.connection()
        connection.execute(text("SELECT 1")).scalar_one()
        revision = MigrationContext.configure(connection).get_current_revision()
    except SQLAlchemyError:
        response.status_code = 503
        return HealthStatus(status="unavailable", db_connected=False, schema_version=None)
    if revision is None:
        response.status_code = 503
        return HealthStatus(status="unmigrated", db_connected=True, schema_version=None)
    return HealthStatus(status="ok", db_connected=True, schema_version=revision)
