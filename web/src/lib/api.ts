import * as z from "zod/mini";
import * as w from "../types/workbench";
import { checkResponse, streamChat } from "./sse";

type Tokens = { desk?: string; event?: string };
type Query = Record<string, string | number | undefined | null>;

function query(values: Query): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(values)) {
    if (value != null) search.set(key, String(value));
  }
  return search.size ? `?${search}` : "";
}

async function request<T>(
  path: string, schema: z.ZodMiniType<T>, signal?: AbortSignal, init?: RequestInit,
): Promise<T> {
  const response = await fetch(path, { ...init, signal });
  await checkResponse(response);
  const value: unknown = await response.json();
  return schema.parse(value);
}

function post(body?: unknown, headers?: Record<string, string>): RequestInit {
  return body === undefined ? { method: "POST", headers } : {
    method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
}

export function createApi() {
  let tokens: Tokens = {};
  const desk = (): Record<string, string> => tokens.desk ? { "X-ShopPilot-Desk-Token": tokens.desk } : {};
  const events = (): Record<string, string> => tokens.event ? { "X-ShopPilot-Event-Token": tokens.event } : {};
  const id = encodeURIComponent;
  return {
    setTokens(next: Tokens) { tokens = { ...next }; },
    health: (s?: AbortSignal) => request("/health", w.HealthStatus, s),
    presets: (s?: AbortSignal) => request("/api/demo/presets", z.array(w.DemoPresetInfo), s),
    reset: (preset: w.DemoPresetId, s?: AbortSignal) =>
      request("/api/demo/reset" + query({ preset }), w.DemoResetResponse, s, post()),
    stream: streamChat,
    chat: (body: w.ChatRequest, debug = false, s?: AbortSignal) =>
      request("/api/chat" + (debug ? "?debug_fsm=true" : ""), w.ChatResponse, s, post(body)),
    close: (session: string, user: string, s?: AbortSignal) =>
      request(`/api/chat/${id(session)}/close`, w.SessionOwnershipDTO, s, post({ user_id: user })),
    messages: (session: string, user: string, s?: AbortSignal) =>
      request(`/api/chat/${id(session)}/messages` + query({ user_id: user }), w.SessionMessagesResponse, s),
    queue: (s?: AbortSignal) => request("/api/desk/queue", z.array(w.DeskQueueItem), s, { headers: desk() }),
    claim: (session: string, body: w.ClaimSessionRequest, s?: AbortSignal) =>
      request(`/api/desk/${id(session)}/claim`, w.SessionOwnershipDTO, s, post(body, desk())),
    reply: (session: string, body: w.HumanReplyRequest, s?: AbortSignal) =>
      request(`/api/desk/${id(session)}/reply`, w.SessionMessageDTO, s, post(body, desk())),
    decide: (session: string, body: w.HumanDecideRequest, s?: AbortSignal) =>
      request(`/api/desk/${id(session)}/decide`, w.DeskDecisionResponse, s, post(body, desk())),
    publish: (body: w.BusinessEventRequest, s?: AbortSignal) =>
      request("/api/events/business", w.BusinessEventResult, s, post(body, events())),
    notifications: (user: string, s?: AbortSignal) =>
      request(`/api/events/notifications/${id(user)}`, z.array(w.TaskNotificationDTO), s, { headers: events() }),
    snapshot: (s?: AbortSignal) => request("/api/debug/snapshot", w.Snapshot, s),
    products: (filters: w.ProductFilters = {}, s?: AbortSignal) =>
      request("/api/debug/products" + query(filters), z.array(w.ProductDTO), s),
    orders: (user: string, status?: w.OrderStatus, limit?: number, s?: AbortSignal) =>
      request(`/api/debug/users/${id(user)}/orders` + query({ status, limit }), z.array(w.OrderSummaryDTO), s),
    orderDetail: (order: string, s?: AbortSignal) =>
      request(`/api/debug/orders/${id(order)}`, w.OrderDetailDTO, s),
    resetSeed: (seed_file: w.BuiltinSeed, s?: AbortSignal) =>
      request("/api/debug/reset-seed", w.SeedLoadResult, s, post({ seed_file })),
  };
}

export type WorkbenchApi = ReturnType<typeof createApi>;
