from sqlalchemy import Executable, select
from sqlalchemy.orm import InstrumentedAttribute, Session

from shoppilot.contracts.common import ReadModel
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError


def exists_by_id(session: Session, key: InstrumentedAttribute[str], value: str) -> bool:
    return session.connection().scalar(select(key).where(key == value)) is not None


def read_views[T: ReadModel](session: Session, query: Executable, view: type[T]) -> tuple[T, ...]:
    # Use the Session's current transaction without ORM autoflush or identity-map reuse.
    return tuple(view.model_validate(row) for row in session.connection().execute(query))


def check_nonnegative(value: int, field: str) -> None:
    if type(value) is not int or value < 0:
        raise ShopPilotDomainError(
            ErrorCode.VALIDATION_ERROR, f"{field} must be a nonnegative integer."
        )
