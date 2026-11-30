"""Commit a business write and its replayable receipt in one transaction."""

import hashlib
import json
import sqlite3
from collections.abc import Callable

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.models import IdempotencyRecord


def canonical_request_hash(payload: dict[str, object]) -> str:
    try:
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "Expected a JSON request.") from exc
    return hashlib.sha256(encoded).hexdigest()


def _claim(session: Session, key: str, operation: str, digest: str) -> bool:
    insert = sqlite_insert if session.get_bind().dialect.name == "sqlite" else pg_insert
    # The reservation is never committed on its own. A competing writer waits for the
    # winner's complete receipt, or acquires the key if the winner rolls back.
    statement = (
        insert(IdempotencyRecord)
        .values(
            idempotency_key=key, operation=operation, request_hash=digest, response_snapshot_json={}
        )
        .on_conflict_do_nothing(index_elements=["idempotency_key", "operation"])
        .returning(IdempotencyRecord.idempotency_key)
    )
    return session.scalar(statement) is not None


def _claim_after_read(session: Session, key: str, operation: str, digest: str) -> bool:
    try:
        return _claim(session, key, operation, digest)
    except OperationalError as exc:
        cause = exc.orig
        if (
            not isinstance(cause, sqlite3.OperationalError)
            or (getattr(cause, "sqlite_errorcode", 0) & 0xFF) != sqlite3.SQLITE_BUSY
        ):
            raise
        # A SQLite WAL read snapshot cannot always be promoted to a writer.
        # No action has run. Retry the reservation as the first SQL of a fresh transaction.
        session.rollback()
        return _claim(session, key, operation, digest)


def _replay(digest: str, stored_hash: str, snapshot: dict[str, object]) -> MutationResult:
    if stored_hash != digest:
        raise ShopPilotDomainError(
            ErrorCode.IDEMPOTENCY_CONFLICT, "Idempotency key already used with a different request."
        )
    return MutationResult.model_validate(snapshot).model_copy(update={"replayed": True})


def read_replay(
    session: Session, *, idempotency_key: str, operation: str, digest: str
) -> MutationResult | None:
    """Read a committed receipt without reserving a key or flushing pending business changes."""
    receipt = select(
        IdempotencyRecord.request_hash, IdempotencyRecord.response_snapshot_json
    ).where(
        IdempotencyRecord.idempotency_key == idempotency_key,
        IdempotencyRecord.operation == operation,
    )
    stored = session.connection().execute(receipt).one_or_none()
    return _replay(digest, stored.request_hash, stored.response_snapshot_json) if stored else None


def execute_idempotent(
    session: Session,
    *,
    idempotency_key: str,
    operation: str,
    payload: dict[str, object],
    action: Callable[[], MutationResult],
) -> MutationResult:
    try:
        if not all(isinstance(s, str) and s.strip() for s in (idempotency_key, operation)):
            raise ShopPilotDomainError(
                ErrorCode.VALIDATION_ERROR, "Missing idempotency key or operation."
            )
        digest = canonical_request_hash(payload)
        already_in_transaction = session.in_transaction()
        result = read_replay(
            session, idempotency_key=idempotency_key, operation=operation, digest=digest
        )
        if result is not None:
            if not already_in_transaction:
                session.commit()
            return result

        session.flush()
        if not _claim_after_read(session, idempotency_key, operation, digest):
            result = read_replay(
                session, idempotency_key=idempotency_key, operation=operation, digest=digest
            )
            assert result is not None  # The competing reservation committed its receipt.
        else:
            result = action()
            if not result.ok:
                raise ShopPilotDomainError(
                    result.error_code or ErrorCode.INVALID_STATE,
                    result.detail or "Business write failed.",
                )
            session.execute(
                update(IdempotencyRecord)
                .where(
                    IdempotencyRecord.idempotency_key == idempotency_key,
                    IdempotencyRecord.operation == operation,
                )
                .values(response_snapshot_json=result.model_dump(mode="json"))
            )
        session.commit()
    except BaseException:
        session.rollback()
        raise
    session.expire_all()
    return result
