import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import sample from "../../../../tests/fixtures/workbench_contract_samples.json";
import { App } from "../../App";
import { createApi } from "../../lib/api";
import { WorkbenchProvider } from "../../state/workbenchStore";
import {
  DemoResetResponse, WorkbenchEvent, type Snapshot, type StreamRequest, type TaskFrameSummary,
} from "../../types/workbench";

const run = DemoResetResponse.parse(sample.reset);
const archived = sample.frames.map(frame => WorkbenchEvent.parse(frame));
const task: TaskFrameSummary = {
  frame_id: "exchange", domain: "after_sales", goal: "换货", status: "active", fsm_state: "CHECK_ELIGIBILITY",
  binding: { order_id: "order-a", item_id: "line-a", order_version: 3, binding_source: "entry_context", confirmed_by_user: true },
};
const suspended: TaskFrameSummary = { ...task, frame_id: "older", goal: "退回另一单", status: "suspended",
  binding: { order_id: "order-b", item_id: "line-b", order_version: 1, binding_source: "inferred_unique", confirmed_by_user: false } };

async function mount(frames: WorkbenchEvent[], initial = run.snapshot, latest = initial) {
  const api = createApi();
  vi.spyOn(api, "presets").mockResolvedValue([run.preset]);
  vi.spyOn(api, "reset").mockResolvedValue({ ...run, snapshot: initial });
  const stream = vi.spyOn(api, "stream").mockImplementation(async function* (body: StreamRequest) {
    yield* frames.filter(f => f.event !== "done");
    yield { event: "done", data: { session_id: body.session_id, ownership_state: "AI_ACTIVE" } };
  });
  vi.spyOn(api, "messages").mockResolvedValue({
    session_id: run.session_id, user_id: run.preset.buyer_user_id, ownership_version: 1, ownership_state: "AI_ACTIVE",
  });
  vi.spyOn(api, "notifications").mockResolvedValue([]);
  vi.spyOn(api, "queue").mockResolvedValue([]);
  const snapshot = vi.spyOn(api, "snapshot").mockResolvedValue(latest);
  render(<WorkbenchProvider client={api}><App /></WorkbenchProvider>);
  const preset = await screen.findByRole("button", { name: "护栏防御" });
  await act(async () => fireEvent.click(preset));
  return { snapshot, stream };
}

async function send() {
  fireEvent.change(screen.getByRole("textbox", { name: "消息" }), { target: { value: "查一下进度" } });
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "发送" })));
}
function card(title: string) {
  return within(screen.getByRole("region", { name: title }));
}
function showTable(name: string) {
  fireEvent.change(screen.getByRole("combobox", { name: "快照表" }), { target: { value: name } });
}

it("renders a real blocked turn with its measured latency and no fabricated FSM transition", async () => {
  await mount(archived);
  await send();
  const fsm = card("状态机与工具");
  expect(fsm.getByText("本轮未派发子任务")).toBeInTheDocument();
  expect(fsm.queryByLabelText("状态跃迁")).not.toBeInTheDocument();
  expect(within(fsm.getByRole("group", { name: "允许工具" })).getByText("无")).toBeInTheDocument();
  expect(within(fsm.getByRole("group", { name: "屏蔽工具" })).getByText("create_after_sales_request")).toBeInTheDocument();
  const guard = card("护栏决策");
  const denied = guard.getByRole("row", { name: /input.*input.instruction_override/ });
  expect(denied).toHaveClass("guard-intervention");
  expect(denied).toHaveTextContent("PROMPT_INJECTION");
  expect(denied).toHaveTextContent("安全模板");
  expect(denied).toHaveTextContent(/0\.027\d* ms/);
  expect(guard.getByRole("row", { name: /output.*放行/ })).not.toHaveClass("guard-intervention");
});

it("exposes the FSM, real tool partitions and ordered calls before the stream finishes", async () => {
  const transition: WorkbenchEvent = { event: "fsm_transition", data: {
    active_domains: ["after_sales", "sales"], start_state: "IDENTIFY_ORDER", end_state: "CHECK_ELIGIBILITY",
    allowed_tools: ["get_order_detail"], blocked_tools: ["cancel_order"], bound_order_id: "order-a", bound_item_id: "line-a",
  } };
  const { stream } = await mount([]);
  let finish!: () => void;
  const gate = new Promise<void>(resolve => { finish = resolve; });
  stream.mockImplementationOnce(async function* (body) {
    yield transition;
    yield { event: "tool_call_result", data: { domain: "after_sales", subtask_id: "exchange", stage: "prepare",
      result: { tool_name: "get_order_detail", ok: true, risk_level: "read", facts: { order_id: "order-a" } } } };
    yield { event: "tool_call_result", data: { domain: "sales", subtask_id: "cart", stage: "execute",
      result: { tool_name: "cancel_order", ok: false, risk_level: "write", error_code: "TOOL_NOT_ALLOWED_IN_STATE" } } };
    await gate;
    yield { event: "done", data: { session_id: body.session_id, ownership_state: "AI_ACTIVE" } };
  });
  await send();
  const fsm = card("状态机与工具");
  expect(fsm.getByLabelText("状态跃迁")).toHaveTextContent("IDENTIFY_ORDER");
  expect(fsm.getByLabelText("当前状态")).toHaveTextContent("CHECK_ELIGIBILITY");
  expect(fsm.getByLabelText("活跃域")).toHaveTextContent("after_sales");
  expect(fsm.getByLabelText("活跃域")).toHaveTextContent("sales");
  const allowed = within(fsm.getByRole("group", { name: "允许工具" }));
  expect(allowed.getByText("get_order_detail")).toBeInTheDocument();
  expect(allowed.queryByText("cancel_order")).not.toBeInTheDocument();
  const calls = within(fsm.getByRole("list", { name: "工具调用" })).getAllByRole("listitem");
  expect(calls[0]).toHaveTextContent(/get_order_detail.*prepare.*成功/);
  expect(calls[0]).toHaveTextContent("order-a");
  expect(calls[1]).toHaveTextContent(/cancel_order.*execute.*TOOL_NOT_ALLOWED_IN_STATE/);
  await act(async () => finish());
  await send();
  expect(card("状态机与工具").queryByLabelText("状态跃迁")).not.toBeInTheDocument();
  expect(screen.queryByText("TOOL_NOT_ALLOWED_IN_STATE")).not.toBeInTheDocument();
});

it("keeps each task binding with its frame, marks the primary frame and renders submitted evidence", async () => {
  await mount([{ event: "task_stack_update", data: {
    active_frame_id: task.frame_id, task_stack: [suspended, task, { ...task, frame_id: "parallel", domain: "sales" }],
    disambiguation: null, pending_service_tasks: [], visual_evidence: [{ kind_hint: "order_screenshot", simulated: true,
      evidence: { attachment_id: "upload-X", kind: null, confidence: 0, needs_human_review: true } }],
  } }]);
  await send();
  const stack = card("任务状态栈");
  const primary = stack.getByRole("group", { name: "主活动帧 exchange" });
  expect(primary).toHaveTextContent(/after_sales.*active.*CHECK_ELIGIBILITY/);
  expect(primary).toHaveTextContent(/order-a.*line-a.*3.*entry_context.*已确认/);
  expect(primary).not.toHaveTextContent("line-b");
  expect(stack.getByRole("group", { name: "挂起帧 older" })).toHaveTextContent(/order-b.*line-b.*1.*inferred_unique.*未确认/);
  expect(stack.getByRole("group", { name: "任务帧 parallel" })).toHaveTextContent("sales");
  expect(stack.getByText(/upload-X/).closest("li")).toHaveTextContent(/order_screenshot.*模拟.*待复核/);
});

it("highlights tool refusal and output regeneration, including the recorded reasons", async () => {
  await mount([
    { event: "guardrail_decision", data: { decision: { layer: "tool", allowed: false, rule_id: "tool.scope",
      violation_type: "STATE_VIOLATION", latency_ms: 2, detail: "当前节点未授权" } } },
    { event: "guardrail_decision", data: { decision: { layer: "output", allowed: false, fallback_action: "regenerate",
      rule_id: "reply.promise", latency_ms: 1.5, detail: "重新核对承诺" } } },
  ]);
  await send();
  const guard = card("护栏决策");
  expect(guard.getByRole("row", { name: /tool.*tool.scope.*拦截.*2 ms.*当前节点未授权/ })).toHaveClass("guard-intervention");
  expect(guard.getByRole("row", { name: /output.*reply.promise.*重新生成.*1.5 ms.*重新核对承诺/ })).toHaveClass("guard-intervention");
});

it("preserves the turn diff across refreshes and joins after-sales stages by case ID only", async () => {
  const initial: Snapshot = { orders: { a: { status: "PAID" } }, service_tasks: {}, skus: { b: { stock: 1 } },
    after_sales: { case1: { after_sales_id: "case1", status: "RETURNING", order_id: "order-a" },
      other: { after_sales_id: "other", status: "APPLIED", order_id: "order-a" } }, dispute_tickets: {} };
  const after: Snapshot = { ...initial, orders: { a: { status: "SHIPPED" } }, skus: {}, dispute_tickets: { t: { open: true } } };
  const { snapshot } = await mount([{ event: "db_diff_snapshot", data: { snapshot: after, diff: {
    orders: { a: { operation: "updated", fields: { status: { before: "PAID", after: "SHIPPED" } } } },
    dispute_tickets: { t: { operation: "added", fields: { open: { before: null, after: true } } } },
    skus: { b: { operation: "removed", fields: { stock: { before: 1, after: null } } } },
  } } }], initial, after);
  showTable("after_sales");
  expect(screen.getAllByText("无关联任务")).toHaveLength(2);
  await send();
  const turn = card("本轮 SSE 变更");
  expect(turn.getByText("PAID").closest("tr")).toHaveTextContent(/status.*PAID.*SHIPPED/);
  expect(turn.getByText("dispute_tickets").closest("section")).toHaveTextContent(/added.*open.*null.*true/);
  expect(turn.getByText("skus").closest("section")).toHaveTextContent(/removed.*stock.*1.*null/);
  const stages = { conversation_state: "ACTIVE", application_state: "APPLIED", fulfillment_state: "RECEIVED", settlement_state: "PENDING" };
  const received: Snapshot = { ...after, after_sales: { ...after.after_sales, case1: { after_sales_id: "case1", status: "RECEIVED", order_id: "order-a" } },
    service_tasks: { delivery: { ...stages, task_id: "delivery", order_id: "order-a", after_sales_id: "case1" } } };
  snapshot.mockResolvedValue(received);
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "刷新消息与进度" })));
  expect(turn.getByText("PAID")).toBeInTheDocument();
  const refresh = card("刷新间变更");
  expect(refresh.getByText("RETURNING").closest("tr")).toHaveTextContent("RECEIVED");
  const linked = screen.getByRole("group", { name: "售后单 case1" });
  expect(linked).toHaveTextContent(/RECEIVED.*delivery.*ACTIVE.*APPLIED.*RECEIVED.*PENDING/);
  expect(screen.getByRole("group", { name: "售后单 other" })).toHaveTextContent("无关联任务");
  showTable("service_tasks");
  expect(screen.getByRole("group", { name: "服务任务 delivery" })).toHaveTextContent(/ACTIVE.*APPLIED.*RECEIVED.*PENDING/);
  const credited: Snapshot = { ...received, after_sales: { ...received.after_sales, case1: { after_sales_id: "case1", status: "REFUNDED" } },
    service_tasks: { delivery: { ...received.service_tasks?.delivery, settlement_state: "CREDITED" } } };
  snapshot.mockResolvedValue(credited);
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "刷新消息与进度" })));
  expect(refresh.getByText("REFUNDED").closest("tr")).toHaveTextContent(/status.*RECEIVED.*REFUNDED/);
  expect(screen.getByRole("group", { name: "服务任务 delivery" })).toHaveTextContent("CREDITED");
  expect(turn.getByText("SHIPPED")).toBeInTheDocument();
  await act(async () => fireEvent.click(screen.getByRole("button", { name: /重置当前剧本/ })));
  expect(card("本轮 SSE 变更").queryByText("SHIPPED")).not.toBeInTheDocument();
  expect(card("刷新间变更").queryByText("REFUNDED")).not.toBeInTheDocument();
});
