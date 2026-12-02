import { afterEach, expect, it, vi } from "vitest";
import sample from "../../../tests/fixtures/workbench_contract_samples.json";
import { createApi } from "./api";

afterEach(() => vi.unstubAllGlobals());

it("scopes desk and event tokens to their own endpoints and only to one client", async () => {
  const fetcher = vi.fn<typeof fetch>(async () => Response.json([]));
  vi.stubGlobal("fetch", fetcher);
  const client = createApi();
  client.setTokens({ desk: "test-desk", event: "test-event" });
  await client.queue();
  await client.notifications("buyer / 甲");
  await client.presets();
  await createApi().queue();
  client.setTokens({});
  await client.queue();
  const requests = fetcher.mock.calls.map(([url, init]) => ({
    url, headers: Object.fromEntries(new Headers(init?.headers)),
  }));
  expect(requests).toEqual([
    { url: "/api/desk/queue", headers: { "x-shoppilot-desk-token": "test-desk" } },
    { url: "/api/events/notifications/" + encodeURIComponent("buyer / 甲"), headers: { "x-shoppilot-event-token": "test-event" } },
    { url: "/api/demo/presets", headers: {} },
    { url: "/api/desk/queue", headers: {} },
    { url: "/api/desk/queue", headers: {} },
  ]);
});

it("rejects malformed success payloads at the HTTP boundary", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(Response.json({ ...sample.reset, snapshot: [] })));
  await expect(createApi().reset("guardrail_defense")).rejects.toThrow();
});
