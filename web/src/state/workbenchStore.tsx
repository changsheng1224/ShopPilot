import {
  createContext, useContext, useEffect, useMemo, useReducer, useRef, useState, type ReactNode,
} from "react";
import { createApi, type WorkbenchApi } from "../lib/api";
import { diffSnapshots } from "../lib/snapshotDiff";
import type * as w from "../types/workbench";

export interface Message {
  id: string;
  role: w.MessageSender | "error";
  text: string;
  attachments?: w.WorkbenchAttachment[];
  drafts?: w.CheckoutDraft[];
}
interface LiveState {
  history: w.SessionMessagesResponse;
  queue: w.DeskQueueItem[];
  notifications: w.TaskNotificationDTO[];
  snapshot: w.Snapshot;
}
export interface WorkbenchState {
  catalog: w.DemoPresetInfo[];
  loadingCatalog: boolean;
  pending: w.DemoPresetId | null;
  session: Pick<w.DemoResetResponse, "session_id" | "preset" | "offline_script_active" | "anchor_time"> | null;
  ownership: w.OwnershipState;
  ownershipVersion: number;
  assignedHumanId: string | null;
  handoffId: string | null;
  messages: Message[];
  events: w.WorkbenchEvent[];
  refreshDiff: w.SnapshotDiff | null;
  snapshot: w.Snapshot;
  queue: w.DeskQueueItem[];
  notifications: w.TaskNotificationDTO[];
  currentReply: string | null;
  turnVersion: number;
  error: string | null;
}
export const initialState: WorkbenchState = {
  catalog: [], loadingCatalog: true, pending: null, session: null,
  ownership: "AI_ACTIVE", ownershipVersion: 1, assignedHumanId: null, handoffId: null,
  messages: [], events: [], snapshot: {}, refreshDiff: null, queue: [], notifications: [],
  currentReply: null, turnVersion: 1, error: null,
};

type Action =
  | { type: "catalog"; presets: w.DemoPresetInfo[] }
  | { type: "reset"; preset: w.DemoPresetId }
  | { type: "ready"; data: w.DemoResetResponse }
  | { type: "failure"; message: string }
  | { type: "wake"; session: string; nextId: string }
  | { type: "start"; session: string; id: string; message: string; attachments?: w.WorkbenchAttachment[] }
  | { type: "event"; session: string; frame: w.WorkbenchEvent }
  | { type: "live"; session: string; data: Partial<LiveState>; error?: string };

function tokenSender(ownership: w.OwnershipState, events: readonly w.WorkbenchEvent[]): "ai_agent" | "system" {
  // The ownership gate returns its waiting message without running a supervisor turn.
  if (ownership !== "PENDING_HANDOFF" && ownership !== "HUMAN_OWNED") return "ai_agent";
  const ran = events.some(e => e.event === "guardrail_decision" || e.event === "handoff_triggered" || e.event === "tool_call_result");
  return ran ? "ai_agent" : "system";
}

function applyFrame(state: WorkbenchState, frame: w.WorkbenchEvent): WorkbenchState {
  if (!state.currentReply) return state;
  if (frame.event === "done" && frame.data.session_id !== state.session?.session_id) return state;
  const next = { ...state, events: [...state.events, frame] };
  const freshOwnership = state.ownershipVersion === state.turnVersion;
  switch (frame.event) {
    case "checkout_draft":
    case "token": {
      const reply = state.messages.find(m => m.id === state.currentReply);
      const message: Message = reply ?? {
        id: state.currentReply, text: "",
        role: tokenSender(state.ownership, state.events),
      };
      const updated = frame.event === "token"
        ? { ...message, text: message.text + frame.data.text }
        : { ...message, drafts: [...(message.drafts ?? []), frame.data.draft] };
      next.messages = reply ? state.messages.map(m => m === reply ? updated : m) : [...state.messages, updated];
      break;
    }
    case "db_diff_snapshot":
      next.snapshot = frame.data.snapshot;
      next.refreshDiff = null;
      break;
    case "handoff_triggered":
      if (freshOwnership) {
        next.handoffId = frame.data.handoff_id;
        next.ownership = frame.data.ownership_state;
      }
      break;
    case "done": {
      const role = tokenSender(frame.data.ownership_state, state.events);
      next.messages = state.messages.map(m => m.id === state.currentReply && m.role !== role ? { ...m, role } : m);
      if (freshOwnership) next.ownership = frame.data.ownership_state;
      next.currentReply = null;
      break;
    }
    case "error":
      next.messages = [...state.messages, { id: state.currentReply + "-error", role: "error", text: frame.data.message }];
      next.error = frame.data.message;
      next.currentReply = null;
      break;
  }
  return next;
}

export function workbenchReducer(state: WorkbenchState, action: Action): WorkbenchState {
  if ("session" in action && action.session !== state.session?.session_id) return state;
  switch (action.type) {
    case "catalog": return { ...state, catalog: action.presets, loadingCatalog: false, error: null };
    case "reset": return { ...initialState, catalog: state.catalog, loadingCatalog: false, pending: action.preset };
    case "ready": {
      if (action.data.preset.preset_id !== state.pending) return state;
      const { snapshot, ...session } = action.data;
      return { ...state, pending: null, session, snapshot };
    }
    case "failure": {
      const messages: Message[] = state.currentReply
        ? [...state.messages, { id: state.currentReply + "-error", role: "error", text: action.message }]
        : state.messages;
      return { ...state, pending: null, loadingCatalog: false, currentReply: null, messages, error: action.message };
    }
    case "wake": {
      if (!state.session) return state;
      return {
        ...initialState, loadingCatalog: false, catalog: state.catalog,
        session: { ...state.session, session_id: action.nextId },
        snapshot: state.snapshot, queue: state.queue, notifications: state.notifications,
      };
    }
    case "start": return {
      ...state, currentReply: action.id, events: [], turnVersion: state.ownershipVersion, error: null,
      messages: [...state.messages, { id: action.id + "-buyer", role: "buyer", text: action.message, attachments: action.attachments }],
    };
    case "event": return applyFrame(state, action.frame);
    case "live": {
      const { history, queue, notifications, snapshot } = action.data;
      if (history && (history.session_id !== action.session || history.user_id !== state.session?.preset.buyer_user_id)) return state;
      const ids = new Set(state.messages.map(m => m.id));
      const remote: Message[] = [];
      for (const m of history?.messages ?? []) {
        if (m.session_id === action.session && (m.sender === "human_agent" || m.sender === "system") && !ids.has(m.message_id)) {
          remote.push({ id: m.message_id, role: m.sender, text: m.content });
          ids.add(m.message_id);
        }
      }
      const ownership = !history || history.ownership_version < state.ownershipVersion ? {} : {
        ownership: history.ownership_state, ownershipVersion: history.ownership_version,
        assignedHumanId: history.assigned_human_id ?? null, handoffId: history.handoff_id ?? null,
      };
      return {
        ...state, ...ownership, queue: queue ?? state.queue, notifications: notifications ?? state.notifications,
        refreshDiff: snapshot ? diffSnapshots(state.snapshot, snapshot) : state.refreshDiff,
        snapshot: snapshot ?? state.snapshot, messages: [...state.messages, ...remote], error: action.error ?? null,
      };
    }
  }
}

/** All panels are derived from the ordered events of the current turn. */
export function projectTurn(events: readonly w.WorkbenchEvent[]) {
  const turn = {
    fsm: null as w.FsmTransitionEvent | null, stack: null as w.TaskStackUpdateEvent | null,
    tools: [] as w.ToolCallResultEvent[], guards: [] as w.GuardrailDecision[],
    database: null as w.DbDiffSnapshotEvent | null, handoff: null as w.HandoffTriggeredEvent | null,
    drafts: [] as w.CheckoutDraft[],
  };
  for (const frame of events) {
    switch (frame.event) {
      case "fsm_transition": turn.fsm = frame.data; break;
      case "task_stack_update": turn.stack = frame.data; break;
      case "tool_call_result": turn.tools.push(frame.data); break;
      case "guardrail_decision": turn.guards.push(frame.data.decision); break;
      case "db_diff_snapshot": turn.database = frame.data; break;
      case "handoff_triggered": turn.handoff = frame.data; break;
      case "checkout_draft": turn.drafts.push(frame.data.draft); break;
    }
  }
  return turn;
}

function describe(error: unknown) {
  return error instanceof Error ? error.message : "请求失败，请重试。";
}

function useWorkbenchController(api: WorkbenchApi) {
  const [state, dispatch] = useReducer(workbenchReducer, initialState);
  const scope = useRef(new AbortController());
  const syncing = useRef<AbortController | null>(null);
  const resetting = useRef(false);
  const writing = useRef(false);
  const [deskBusy, setDeskBusy] = useState(false);
  const sending = useRef(false);
  const [catalogAttempt, setCatalogAttempt] = useState(0);

  useEffect(() => {
    const request = new AbortController();
    void api.presets(request.signal).then(presets => {
      if (!request.signal.aborted) dispatch({ type: "catalog", presets });
    }).catch((error: unknown) => {
      if (!request.signal.aborted) dispatch({ type: "failure", message: describe(error) });
    });
    return () => request.abort();
  }, [api, catalogAttempt]);

  useEffect(() => () => { scope.current.abort(); syncing.current?.abort(); }, []);

  async function reset(preset: w.DemoPresetId) {
    // Serialise destructive resets. Cancelling a fetch cannot undo an accepted server reset.
    if (resetting.current || writing.current) return;
    resetting.current = true;
    scope.current.abort();
    syncing.current?.abort();
    const next = new AbortController();
    scope.current = next;
    sending.current = false;
    dispatch({ type: "reset", preset });
    try {
      const data = await api.reset(preset, next.signal);
      if (!next.signal.aborted) dispatch({ type: "ready", data });
    } catch (error) {
      if (!next.signal.aborted) dispatch({ type: "failure", message: describe(error) });
    } finally {
      if (scope.current === next) resetting.current = false;
    }
  }

  async function syncSession(session: WorkbenchState["session"]) {
    if (!session || resetting.current) return;
    syncing.current?.abort();
    const request = new AbortController();
    syncing.current = request;
    const signal = AbortSignal.any([scope.current.signal, request.signal]);
    const id = session.session_id;
    const user = session.preset.buyer_user_id;
    const results = await Promise.allSettled([
      api.messages(id, user, signal), api.queue(signal), api.notifications(user, signal), api.snapshot(signal),
    ] as const);
    if (signal.aborted) return;
    const [history, queue, notifications, snapshot] = results;
    const failure = results.find(result => result.status === "rejected");
    dispatch({
      type: "live", session: id, error: failure ? describe(failure.reason) : undefined,
      data: {
        history: history.status === "fulfilled" ? history.value : undefined,
        queue: queue.status === "fulfilled" ? queue.value : undefined,
        notifications: notifications.status === "fulfilled" ? notifications.value : undefined,
        snapshot: snapshot.status === "fulfilled" ? snapshot.value : undefined,
      },
    });
  }

  async function deskOperation<T>(operation: (signal: AbortSignal) => Promise<T>): Promise<T> {
    if (!state.session || resetting.current || writing.current) throw new Error("请等待当前操作完成。");
    writing.current = true;
    setDeskBusy(true);
    const signal = scope.current.signal;
    try {
      return await operation(signal);
    } finally {
      try {
        // Even a rejected claim can mean another agent now owns the selected session.
        if (!signal.aborted) await syncSession(state.session);
      } finally {
        writing.current = false;
        setDeskBusy(false);
      }
    }
  }

  type SendOptions = Omit<w.StreamRequest, "session_id" | "user_id" | "message">;

  async function sendTurn(session: NonNullable<WorkbenchState["session"]>, message: string, options: SendOptions) {
    sending.current = true;
    syncing.current?.abort();
    const { signal } = scope.current;
    const id = session.session_id;
    dispatch({ type: "start", session: id, id: crypto.randomUUID(), message, attachments: options.attachments });
    try {
      for await (const frame of api.stream({ ...options, session_id: id, user_id: session.preset.buyer_user_id, message }, signal)) {
        if (signal.aborted) return;
        if (frame.event === "done" && frame.data.session_id !== id) throw new Error("结束事件的会话不匹配。");
        if (frame.event === "db_diff_snapshot") syncing.current?.abort();
        dispatch({ type: "event", session: id, frame });
      }
    } catch (error) {
      if (!signal.aborted) dispatch({ type: "failure", message: describe(error) });
      return;
    } finally {
      if (!signal.aborted) sending.current = false;
    }
    if (!signal.aborted) await syncSession(session);
  }

  function send(message: string, options: SendOptions = {}) {
    if (!state.session || !message.trim() || resetting.current || sending.current) return Promise.resolve();
    return sendTurn(state.session, message, options);
  }

  function wakeFromNotification(note: w.TaskNotificationDTO) {
    const session = state.session;
    if (!session || sending.current || writing.current || resetting.current || note.read_at ||
        note.audience !== "buyer" || note.user_id !== session.preset.buyer_user_id) return;
    scope.current.abort();
    syncing.current?.abort();
    scope.current = new AbortController();
    const nextId = crypto.randomUUID();
    dispatch({ type: "wake", session: session.session_id, nextId });
    return sendTurn({ ...session, session_id: nextId }, "请继续办理这条通知对应的事项。", {
      wakeup_notification_id: note.notification_id,
    });
  }

  const turn = useMemo(() => projectTurn(state.events), [state.events]);
  return { state, turn, api, deskOperation, deskBusy, reset, send, wakeFromNotification, syncLiveState: () => syncSession(state.session), reloadCatalog: () => setCatalogAttempt(n => n + 1) };
}
const Store = createContext<ReturnType<typeof useWorkbenchController> | null>(null);

export function WorkbenchProvider({ children, client }: { children: ReactNode; client?: WorkbenchApi }) {
  const [defaultApi] = useState(createApi);
  const controller = useWorkbenchController(client ?? defaultApi);
  return <Store.Provider value={controller}>{children}</Store.Provider>;
}

export function useWorkbench() {
  const controller = useContext(Store);
  if (!controller) throw new Error("缺少工作台会话上下文。");
  return controller;
}
