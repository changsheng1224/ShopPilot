import { expect, it } from "vitest";
import { diffSnapshots } from "./snapshotDiff";

it("compares stored JSON by value and preserves presence changes for empty rows and null fields", () => {
  const before = { orders: {
    previous: {}, a: { address: { city: "上海", lines: [1, 2] }, paid: true, items: [1, 2], note: null },
  } };
  const after = { orders: {
    next: {}, a: { address: { lines: [1, 2], city: "上海" }, paid: 1, items: [2, 1] },
  } };
  expect(diffSnapshots(before, after)).toEqual({ orders: {
    previous: { operation: "removed", fields: {} }, next: { operation: "added", fields: {} },
    a: { operation: "updated", fields: {
      paid: { before: true, after: 1 }, items: { before: [1, 2], after: [2, 1] }, note: { before: null, after: null },
    } },
  } });
});
