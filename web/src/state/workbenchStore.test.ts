import { createElement, type ReactNode } from "react";
import { act, renderHook, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import sample from "../../../tests/fixtures/workbench_contract_samples.json";
import { createApi } from "../lib/api";
import { DemoResetResponse, SessionMessagesResponse, WorkbenchEvent, formatCents } from "../types/workbench";
import { initialState, projectTurn, useWorkbench, WorkbenchProvider, workbenchReducer } from "./workbenchStore";

const run = DemoResetResponse.parse(sample.reset);
const session = run.session_id;
const history = SessionMessagesResponse.parse(sample.messages);
const started = () => workbenchReducer(
  workbenchReducer(initialState, { type: "reset", preset: run.preset.preset_id }), { type: "ready", data: run },
);

it("retains blocked and failed turns through empty, repeated and stale ownership syncs", () => {
  let state = workbenchReducer(started(), { type: "start", session, message: "买家请求", id: "one" });
  for (const raw of sample.frames) state = workbenchReducer(state, { type: "event", session, frame: WorkbenchEvent.parse(raw) });
  const reply = sample.frames.filter(f => f.event === "token").map(f => f.data.text).join("");
  expect(state.events).toEqual(sample.frames);
  const turn = projectTurn(state.events);
  expect(turn.fsm?.start_state).toBe(null);
  expect(turn.stack?.task_stack).toEqual([]);
  expect(turn.guards.map(d => d.layer)).toEqual(["input", "output"]);
  expect(turn.database).toEqual({ diff: {}, snapshot: sample.reset.snapshot });
  expect(state.snapshot).toEqual(sample.reset.snapshot);
  expect(state.messages.map(m => m.text)).toEqual(["买家请求", reply]);
  state = workbenchReducer(state, { type: "start", session, message: "再问", id: "two" });
  state = workbenchReducer(state, { type: "failure", message: "事件流意外中断" });
  const local = state.messages;
  expect(local.at(-1)).toMatchObject({ role: "error", text: "事件流意外中断" });
  const sync = (h: SessionMessagesResponse) => {
    state = workbenchReducer(state, { type: "live", session, data: { history: h, queue: [], notifications: [], snapshot: run.snapshot } });
  };
  sync(history);
  expect(state.messages).toEqual(local);
  const desk = { ...history, ownership_version: 3, ownership_state: "HUMAN_OWNED" as const,
    handoff_id: "handoff", assigned_human_id: "客服甲",
    messages: (["human_agent", "system", "buyer", "ai_agent"] as const).map(sender => ({
      sender, content: sender, message_id: sender, session_id: session, sender_id: "客服甲", created_at: run.anchor_time,
    })),
  };
  sync(desk); sync(desk); sync(history);
  expect(state.messages.map(m => m.id)).toEqual([...local.map(m => m.id), "human_agent", "system"]);
  expect(state).toMatchObject({ ownershipVersion: 3, ownership: "HUMAN_OWNED", assignedHumanId: "客服甲", handoffId: "handoff" });
  expect(workbenchReducer(state, { type: "live", session: "old", data: { history, queue: [], notifications: [], snapshot: {} } })).toBe(state);
});

it("preserves domain frames in order and appends chunks to the same AI message", () => {
  let state = workbenchReducer(started(), { type: "start", session, id: "r", message: "处理订单" });
  const frames: WorkbenchEvent[] = [
    { event: "tool_call_result", data: { subtask_id: "order", domain: "order", stage: "execute", result: { ok: true, tool_name: "get_order_detail", risk_level: "read" } } },
    { event: "handoff_triggered", data: { handoff_id: "h", ownership_state: "PENDING_HANDOFF", reason_code: "AMOUNT_EXCEEDED", handoff: null } },
    { event: "checkout_draft", data: { draft: { draft_id: "cart", notice: "须买家确认", quote: { user_id: "buyer", in_stock: true, items: [],
      original_total_cents: 12900, discount_total_cents: 1000, final_payable_cents: 11900, price_snapshot_at: run.anchor_time } } } },
    { event: "token", data: { text: "请" } }, { event: "token", data: { text: "确认。" } },
    { event: "done", data: { session_id: session, ownership_state: "PENDING_HANDOFF" } },
  ];
  for (const frame of frames) state = workbenchReducer(state, { type: "event", session, frame });
  expect(state.events).toEqual(frames);
  const turn = projectTurn(state.events);
  expect(turn.tools[0]?.result.tool_name).toBe("get_order_detail");
  expect(turn.handoff?.handoff_id).toBe("h");
  expect(turn.drafts[0]?.quote.final_payable_cents).toBe(11900);
  expect(state.messages.map(m => m.text)).toEqual(["处理订单", "请确认。"]);
  expect(state).toMatchObject({ ownership: "PENDING_HANDOFF", handoffId: "h", currentReply: null });
  expect(formatCents(11900)).toMatch(/119\.00$/);
  expect(formatCents(Number.MAX_SAFE_INTEGER)).toMatch(/90,071,992,547,409\.91$/);
  expect(() => formatCents(1.2)).toThrow();
});

it("aborts an in-flight turn on reset, clears the panels and rejects late data", async () => {
  const api = createApi();
  vi.spyOn(api, "presets").mockResolvedValue([run.preset]);
  const reset = vi.spyOn(api, "reset").mockResolvedValueOnce(run);
  let release!: () => void;
  const late = new Promise<void>(resolve => { release = resolve; });
  let oldSignal: AbortSignal | undefined;
  vi.spyOn(api, "stream").mockImplementation(async function* (_, signal) {
    oldSignal = signal;
    yield { event: "token", data: { text: "旧回复" } };
    await late;
    yield { event: "token", data: { text: "过期回复" } };
  });
  const wrapper = ({ children }: { children: ReactNode }) => createElement(WorkbenchProvider, { client: api, children });
  const { result } = renderHook(useWorkbench, { wrapper });
  await waitFor(() => expect(result.current.state.catalog).toHaveLength(1));
  expect(reset).not.toHaveBeenCalled();
  await act(() => result.current.reset("guardrail_defense"));
  let oldTurn!: Promise<void>;
  act(() => { oldTurn = result.current.send("旧问题"); });
  await waitFor(() => expect(result.current.state.messages.at(-1)?.text).toBe("旧回复"));
  const next = { ...run, session_id: "next", preset: { ...run.preset, preset_id: "async_lifecycle" as const }, snapshot: {} };
  let finishReset!: (v: DemoResetResponse) => void;
  reset.mockReturnValueOnce(new Promise(resolve => { finishReset = resolve; }));
  let replacing!: Promise<void>;
  act(() => { replacing = result.current.reset("async_lifecycle"); });
  expect(oldSignal?.aborted).toBe(true);
  expect(result.current.state).toMatchObject({ session: null, pending: "async_lifecycle", snapshot: {}, messages: [], events: [] });
  await act(async () => { finishReset(next); await replacing; release(); await oldTurn; });
  expect(result.current.state.session?.session_id).toBe("next");
  expect(result.current.state.messages).toEqual([]);
});

it("places a terminal stream error in the local conversation", () => {
  const active = workbenchReducer(started(), { type: "start", session, id: "r", message: "查询" });
  const state = workbenchReducer(active, { type: "event", session, frame: { event: "error", data: { error_code: "LLM_UNAVAILABLE", message: "服务暂不可用" } } });
  expect(state.messages.at(-1)).toMatchObject({ role: "error", text: "服务暂不可用" });
  expect(state.currentReply).toBeNull();
});

it("keeps an authorized history update when the desk queue rejects its token", async () => {
  const api = createApi();
  vi.spyOn(api, "presets").mockResolvedValue([run.preset]);
  vi.spyOn(api, "reset").mockResolvedValue(run);
  vi.spyOn(api, "messages").mockResolvedValue({ ...history, ownership_state: "HUMAN_OWNED", ownership_version: 3 });
  vi.spyOn(api, "queue").mockRejectedValue(new Error("坐席凭证无效"));
  vi.spyOn(api, "notifications").mockResolvedValue([]);
  vi.spyOn(api, "snapshot").mockResolvedValue(run.snapshot);
  const wrapper = ({ children }: { children: ReactNode }) => createElement(WorkbenchProvider, { client: api, children });
  const { result } = renderHook(useWorkbench, { wrapper });
  await act(() => result.current.reset(run.preset.preset_id));
  await act(() => result.current.syncLiveState());
  expect(result.current.state).toMatchObject({ ownership: "HUMAN_OWNED", ownershipVersion: 3, error: "坐席凭证无效" });
  vi.mocked(api.queue).mockResolvedValue([]);
  await act(() => result.current.syncLiveState());
  expect(result.current.state.error).toBeNull();
});

it("surfaces a broken HTTP response stream without losing the received Chinese text", async () => {
  const api = createApi();
  vi.spyOn(api, "presets").mockResolvedValue([run.preset]);
  vi.spyOn(api, "reset").mockResolvedValue(run);
  const fetcher = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(
    'event: token\ndata: {"text":"已收到"}\n\n', { headers: { "Content-Type": "text/event-stream" } },
  ));
  try {
    const wrapper = ({ children }: { children: ReactNode }) => createElement(WorkbenchProvider, { client: api, children });
    const { result } = renderHook(useWorkbench, { wrapper });
    await act(() => result.current.reset(run.preset.preset_id));
    await act(() => result.current.send("订单进度？"));
    const sent = fetcher.mock.calls[0];
    expect(sent?.[0]).toBe("/api/chat/stream");
    expect(JSON.parse(String(sent?.[1]?.body))).toEqual({
      session_id: session, user_id: run.preset.buyer_user_id, message: "订单进度？",
    });
    expect(result.current.state.messages.map(m => [m.role, m.text])).toEqual([
      ["buyer", "订单进度？"], ["ai_agent", "已收到"], ["error", "事件流意外中断，未收到结束事件。"],
    ]);
  } finally { fetcher.mockRestore(); }
});

it("drops all four results of an earlier sync after switching sessions", async () => {
  const api = createApi();
  vi.spyOn(api, "presets").mockResolvedValue([run.preset]);
  vi.spyOn(api, "reset").mockResolvedValueOnce(run).mockResolvedValueOnce({ ...run, session_id: "new", snapshot: {} });
  let finish!: (data: SessionMessagesResponse) => void;
  const messages = vi.spyOn(api, "messages").mockReturnValue(new Promise(resolve => { finish = resolve; }));
  vi.spyOn(api, "notifications").mockResolvedValue([]);
  vi.spyOn(api, "queue").mockResolvedValue([]);
  vi.spyOn(api, "snapshot").mockResolvedValue(run.snapshot);
  const wrapper = ({ children }: { children: ReactNode }) => createElement(WorkbenchProvider, { client: api, children });
  const { result } = renderHook(useWorkbench, { wrapper });
  await act(() => result.current.reset(run.preset.preset_id));
  const old = result.current.syncLiveState();
  await act(() => result.current.reset(run.preset.preset_id));
  expect(messages.mock.calls[0]?.[2]?.aborted).toBe(true);
  await act(async () => {
    finish({ ...history, ownership_version: 5, ownership_state: "RESOLVED" });
    await old;
  });
  expect(result.current.state).toMatchObject({ session: { session_id: "new" }, ownership: "AI_ACTIVE", ownershipVersion: 1, snapshot: {} });
});
