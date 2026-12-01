from sqlalchemy import select, update
from sqlalchemy.orm import Session

from shoppilot.contracts.dto import AfterSalesStatus
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.models import AfterSales, Order, SupportSession


def versioned_entity[T: (Order, AfterSales)](
    session: Session,
    model: type[T],
    entity_id: str,
    expected_version: int,
    *,
    for_update: bool = False,
) -> T:
    if type(expected_version) is not int or expected_version < 1:
        raise ShopPilotDomainError(
            ErrorCode.VALIDATION_ERROR, "Expected a positive integer version."
        )
    entity = session.get(model, entity_id, populate_existing=True, with_for_update=for_update)
    if entity is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, f"{model.__tablename__} record not found.")
    if entity.version != expected_version:
        raise ShopPilotDomainError(ErrorCode.VERSION_CONFLICT, "The stored version has changed.")
    return entity


def update_with_optimistic_lock(
    session: Session,
    model: type[Order] | type[AfterSales],
    entity_id: str,
    expected_version: int,
    values: dict[str, object],
) -> int:
    pk = model.__mapper__.primary_key[0]
    if "version" in values or pk.key in values:
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Identity and version are managed.")
    version = session.scalar(
        update(model)
        .where(pk == entity_id, model.version == expected_version)
        .values(**values, version=model.version + 1)
        .returning(model.version)
    )
    if version is not None:
        return version
    if session.scalar(select(pk).where(pk == entity_id)) is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, f"{model.__tablename__} record not found.")
    raise ShopPilotDomainError(ErrorCode.VERSION_CONFLICT, "The stored version has changed.")


def update_session_ownership(
    session: Session,
    session_id: str,
    *,
    expected_state: str,
    expected_version: int,
    ownership_state: str,
    assigned_human_id: str | None = None,
    handoff_reason_code: str | None = None,
    clear_assignee: bool = False,
) -> int | None:
    values: dict[str, object] = {"ownership_state": ownership_state}
    if clear_assignee or assigned_human_id is not None:
        values["assigned_human_id"] = assigned_human_id
    if handoff_reason_code is not None:
        values["handoff_reason_code"] = handoff_reason_code
    return session.scalar(
        update(SupportSession)
        .where(
            SupportSession.session_id == session_id,
            SupportSession.ownership_state == expected_state,
            SupportSession.ownership_version == expected_version,
        )
        .values(**values, ownership_version=SupportSession.ownership_version + 1)
        .returning(SupportSession.ownership_version)
    )


def ensure_order_unshipped(order: Order) -> None:
    if order.status not in {"CREATED", "PAID"} or order.shipped_at is not None:
        raise ShopPilotDomainError(
            ErrorCode.INVALID_STATE, "Only unshipped open orders allow this change."
        )


def ensure_after_sales_transition(request: AfterSales, target: AfterSalesStatus) -> None:
    edges: dict[str, set[str]] = {
        "APPLIED": {"APPROVED", "REJECTED", "CLOSED"},
        "APPROVED": (
            {"REFUNDED", "CLOSED"}
            if request.after_sales_type == "REFUND_ONLY"
            else {"RETURNING", "CLOSED"}
        ),
        "RETURNING": {"RECEIVED"},
        "RECEIVED": (
            {"CLOSED", "REJECTED"}
            if request.after_sales_type == "EXCHANGE"
            else {"REFUNDED", "REJECTED"}
        ),
        "REJECTED": {"CLOSED"},
        "REFUNDED": {"CLOSED"},
    }
    if target not in edges.get(request.status, set()):
        raise ShopPilotDomainError(
            ErrorCode.INVALID_STATE,
            f"Cannot move {request.after_sales_type} from {request.status} to {target}.",
        )
