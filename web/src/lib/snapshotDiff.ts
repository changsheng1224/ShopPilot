import type { FieldChange, JsonValue, RowChange, Snapshot, SnapshotDiff } from "../types/workbench";

// Compare JSON objects independent of key order, while preserving array order and value types.
function canonical(value: JsonValue | undefined): string | undefined {
  return JSON.stringify(value, (_key: string, entry: JsonValue) =>
    entry !== null && typeof entry === "object" && !Array.isArray(entry)
      ? Object.fromEntries(Object.keys(entry).sort().map(key => [key, entry[key]]))
      : entry);
}

function entries<T>(records: Record<string, T> = {}) {
  return new Map(Object.entries(records));
}

export function diffSnapshots(before: Snapshot, after: Snapshot): SnapshotDiff {
  const previous = entries(before);
  const current = entries(after);
  const tables = new Map<string, Record<string, RowChange>>();
  for (const name of new Set([...previous.keys(), ...current.keys()])) {
    const oldRows = entries(previous.get(name));
    const newRows = entries(current.get(name));
    const changes = new Map<string, RowChange>();
    for (const id of new Set([...oldRows.keys(), ...newRows.keys()])) {
      const left = entries(oldRows.get(id));
      const right = entries(newRows.get(id));
      const fields = new Map<string, FieldChange>();
      for (const key of new Set([...left.keys(), ...right.keys()])) {
        const a = left.get(key);
        const b = right.get(key);
        if (a !== b && canonical(a) !== canonical(b)) {
          fields.set(key, { before: a ?? null, after: b ?? null });
        }
      }
      const operation = !oldRows.has(id) ? "added" : !newRows.has(id) ? "removed" : "updated";
      if (fields.size || operation !== "updated") changes.set(id, { operation, fields: Object.fromEntries(fields) });
    }
    if (changes.size) tables.set(name, Object.fromEntries(changes));
  }
  return Object.fromEntries(tables);
}
