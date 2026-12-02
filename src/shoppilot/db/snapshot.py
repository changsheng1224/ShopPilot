"""JSON-compatible snapshots of stored business facts, ordered by table and primary key."""

import hashlib
import json
from collections.abc import Collection
from datetime import UTC, datetime
from typing import Literal, TypedDict

from alembic.migration import MigrationContext
from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.db.models import Base

type Snapshot = dict[str, dict[str, dict[str, JsonValue]]]

# Conversation and event logs are operational. service_tasks stays in the business snapshot.
_OPERATIONAL_TABLES = frozenset(
    {
        "eval_batch_runs",
        "eval_trial_records",
        "qa_reports",
        "sessions",
        "session_messages",
        "handoff_packages",
        "human_decision_audits",
        "business_events",
        "task_notifications",
    }
)


class FieldChange(TypedDict):
    before: JsonValue
    after: JsonValue


class RowChange(TypedDict):
    operation: Literal["added", "removed", "updated"]
    fields: dict[str, FieldChange]


type SnapshotDiff = dict[str, dict[str, RowChange]]


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _json_value(value: object) -> JsonValue:
    if isinstance(value, datetime):
        utc_value = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        return utc_value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(value[key]) for key in sorted(value)}
    raise TypeError(f"Unsupported snapshot value: {type(value).__name__}")


def export_db_snapshot(
    session: Session,
    *,
    ignore_tables: Collection[str] = ("alembic_version", "idempotency_records"),
    ignore_fields: Collection[str] = ("created_at", "updated_at"),
    include_idempotency: bool = False,
    include_audit: bool = False,
    include_operational: bool = False,
) -> Snapshot:
    connection = session.connection()
    snapshot: Snapshot = {}
    for name, table in sorted(Base.metadata.tables.items()):
        if name == "idempotency_records":
            if not include_idempotency:
                continue
        elif name == "guardrail_audit_logs":
            if not include_audit:
                continue
        elif name in _OPERATIONAL_TABLES:
            if not include_operational:
                continue
        elif name in ignore_tables:
            continue
        records = snapshot[name] = {}
        pk = tuple(table.primary_key)
        for row in connection.execute(select(table).order_by(*pk)).mappings():
            key = str(row[pk[0]]) if len(pk) == 1 else _canonical_json([row[col] for col in pk])
            records[key] = {
                col.name: _json_value(row[col])
                for col in table.columns
                if col.name not in ignore_fields
            }
    if "alembic_version" not in ignore_tables:
        heads = MigrationContext.configure(connection).get_current_heads()
        snapshot["alembic_version"] = {
            head: {} if "version_num" in ignore_fields else {"version_num": head}
            for head in sorted(heads)
        }
    return dict(sorted(snapshot.items()))


def compute_db_state_hash(snapshot: Snapshot) -> str:
    return hashlib.sha256(_canonical_json(snapshot).encode("utf-8")).hexdigest()


def diff_db_snapshots(before: Snapshot, after: Snapshot) -> SnapshotDiff:
    result: SnapshotDiff = {}
    for name in sorted(before.keys() | after.keys()):
        old_table, new_table = before.get(name, {}), after.get(name, {})
        for key in sorted(old_table.keys() | new_table.keys()):
            old, new = old_table.get(key, {}), new_table.get(key, {})
            fields: dict[str, FieldChange] = {}
            for field in sorted(old.keys() | new.keys()):
                left, right = old.get(field), new.get(field)
                # JSON distinguishes true from 1; Python equality alone would hide this change.
                if (
                    field not in old
                    or field not in new
                    or _canonical_json(left) != _canonical_json(right)
                ):
                    fields[field] = {"before": left, "after": right}
            operation: Literal["added", "removed", "updated"] = (
                "added"
                if key not in old_table
                else "removed"
                if key not in new_table
                else "updated"
            )
            if fields or operation != "updated":
                result.setdefault(name, {})[key] = {"operation": operation, "fields": fields}
    return result
