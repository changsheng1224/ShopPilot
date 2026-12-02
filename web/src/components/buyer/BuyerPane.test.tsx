import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterAll, afterEach, beforeAll, expect, it, vi } from "vitest";
import sample from "../../../../tests/fixtures/workbench_contract_samples.json";
import { App } from "../../App";
import { createApi } from "../../lib/api";
import { WorkbenchProvider } from "../../state/workbenchStore";
import {
  DemoResetResponse, formatCents, type CheckoutDraft, type DisambiguationCard,
  type OutOfStockItem, type SessionMessagesResponse, type StreamRequest,
  type WorkbenchEvent,
} from "../../types/workbench";

const original = DemoResetResponse.parse(sample.reset);
const entries = original.preset.available_entries;
const run = { ...original, preset: { ...original.preset, initial_entry_context: entries.find(e => e.entry_type === "product")! } };
const user = run.preset.buyer_user_id;
const draft: CheckoutDraft = {
  draft_id: "draft-real-quote", notice: "价格与库存以结算时为准。",
  quote: { user_id: user, in_stock: true, original_total_cents: 12345, discount_total_cents: 345,
    final_payable_cents: 12000, price_snapshot_at: run.anchor_time,
    items: [{ product_id: "headset", shop_id: "audio", sku_id: "blue", product_name: "蓝色耳机",
      category: "音频", qty: 1, unit_price_cents: 12345, subtotal_cents: 12345 }],
    applied_discounts: [
      { layer: "full_reduction", label: "春季满减", discount_cents: 150 },
      { layer: "shop", label: "春日券", discount_cents: 100 },
      { layer: "platform", label: "通用券", discount_cents: 60 },
      { layer: "vip", label: "会员", discount_cents: 40 },
      { layer: "floor_adjustment", label: "收回优惠", discount_cents: 5 },
    ] },
};
const shortage: OutOfStockItem = { sku_id: "blue", product_id: "headset", available_stock: 0, requested_qty: 1,
  alternatives: [{ sku_id: "white", product_id: "headset", available_stock: 4, frozen_stock: 0,
    price_cents: 10101, specs: { 颜色: "珍珠白" } }] };

async function mount(frames: WorkbenchEvent[] = [], offline = true) {
  const api = createApi();
  vi.spyOn(api, "presets").mockResolvedValue([run.preset]);
  const reset = vi.spyOn(api, "reset").mockResolvedValue({ ...run, offline_script_active: offline });
  const stream = vi.spyOn(api, "stream").mockImplementation(async function* (body: StreamRequest) {
    yield* frames;
    yield { event: "token", data: { text: "已收到" } };
    yield { event: "done", data: { session_id: body.session_id, ownership_state: "AI_ACTIVE" } };
  });
  const messages = vi.spyOn(api, "messages").mockImplementation(async id => ({
    session_id: id, user_id: user, ownership_state: "AI_ACTIVE", ownership_version: 1, messages: [],
  }));
  vi.spyOn(api, "queue").mockResolvedValue([]);
  const notes = vi.spyOn(api, "notifications").mockResolvedValue([]);
  vi.spyOn(api, "snapshot").mockResolvedValue(run.snapshot);
  render(<WorkbenchProvider client={api}><App /></WorkbenchProvider>);
  fireEvent.click(await screen.findByRole("button", { name: "护栏防御" }));
  await screen.findByText(run.preset.goal_summary);
  return { stream, reset, messages, notes };
}
function sendText(value: string) {
  fireEvent.change(screen.getByRole("textbox", { name: "消息" }), { target: { value } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));
}

// jsdom does not implement the modal top layer; reproduce its open/closed DOM state here.
beforeAll(() => {
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: { configurable: true, value(this: HTMLDialogElement) { this.setAttribute("open", ""); } },
    close: { configurable: true, value(this: HTMLDialogElement) { this.removeAttribute("open"); } },
  });
});
afterAll(() => {
  Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
  Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
});
afterEach(() => vi.unstubAllGlobals());

it("uses the selected seed entity and fills a suggested prompt without sending it", async () => {
  const { stream } = await mount();
  const prompt = run.preset.suggested_prompts[0]!;
  fireEvent.click(screen.getByText("剧本建议用语"));
  fireEvent.click(screen.getByRole("button", { name: prompt }));
  expect(screen.getByRole("textbox", { name: "消息" })).toHaveValue(prompt);
  expect(stream).not.toHaveBeenCalled();
  const type = screen.getByLabelText("会话入口");
  expect(type).toHaveValue("product");
  for (const [i, entry] of entries.entries()) {
    fireEvent.change(type, { target: { value: entry.entry_type } });
    if (entry.entry_type !== "platform") fireEvent.change(screen.getByLabelText("入口实体"), { target: { value: String(i) } });
    await act(async () => sendText("查订单"));
    expect(stream.mock.calls.at(-1)?.[0]).toMatchObject({ entry_context: entry, message: "查订单" });
  }
});

it("rejects unsupported and oversized files, removes a file and sends exact bytes with its hint", async () => {
  const { stream } = await mount();
  const upload = screen.getByLabelText("上传图片");
  function select(file: File) { fireEvent.change(upload, { target: { files: [file] } }); }
  select(new File(["wrong"], "notes.txt", { type: "text/plain" }));
  expect(await screen.findByRole("alert")).toHaveTextContent(/JPEG.*PNG.*WebP/i);
  select(new File([new Uint8Array(5 * 1024 * 1024 + 1)], "big.png", { type: "image/png" }));
  expect(await screen.findByRole("alert")).toHaveTextContent(/5\s*MB/);
  const file = new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10])], "面单.png", { type: "image/png" });
  select(file);
  fireEvent.click(await screen.findByRole("button", { name: "移除 面单.png" }));
  expect(screen.getByRole("button", { name: "发送" })).toBeDisabled();
  select(file);
  fireEvent.change(await screen.findByLabelText("面单.png 的图片类型"), { target: { value: "logistics_label" } });
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "发送" })));
  const request = stream.mock.calls[0]?.[0];
  expect(request?.message).toBe("请查看我上传的图片。");
  expect(request?.attachments).toEqual([{ attachment_id: expect.any(String), mime_type: "image/png",
    data_base64: "iVBORw0KGgo=", kind_hint: "logistics_label" }]);
  expect(within(screen.getByRole("list", { name: "会话记录" })).getByRole("img")).toBeInTheDocument();
});

it("shows both handoff states and distinguishes buyer, AI, human and system messages", async () => {
  const { messages } = await mount();
  await act(async () => sendText("您好"));
  const history: SessionMessagesResponse = { session_id: run.session_id, user_id: user, ownership_state: "PENDING_HANDOFF",
    ownership_version: 2, messages: [
      { session_id: run.session_id, message_id: "m1", sender: "system", sender_id: "service", content: "已入队", created_at: run.anchor_time },
    ] };
  messages.mockResolvedValue(history);
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "刷新消息与进度" })));
  expect(screen.getByText(/等待人工接管.*AI 已锁定/)).toBeInTheDocument();
  messages.mockResolvedValue({ ...history, ownership_state: "HUMAN_OWNED", ownership_version: 3, messages: [
    ...(history.messages ?? []), { session_id: run.session_id, message_id: "m2", sender: "human_agent",
      sender_id: "desk", content: "我来核对", created_at: run.anchor_time },
  ] });
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "刷新消息与进度" })));
  expect(screen.getByText(/人工客服已接管.*AI 已锁定/)).toBeInTheDocument();
  const log = within(screen.getByRole("list", { name: "会话记录" }));
  for (const role of ["买家", "AI 客服", "人工坐席", "系统"]) expect(log.getByText(role)).toBeInTheDocument();
});

it("shows order choices with specs, status and paid cents, then sends the chosen order ID", async () => {
  const option = { option_id: "first", order_id: "order-A", item_id: "line-A", sku_id: "blue",
    product_name: "耳机", specs_summary: "蓝色", order_status: "DELIVERED" as const, paid_cents: 4350, created_at: run.anchor_time };
  const card: DisambiguationCard = { frame_id: "frame", domain: "order", reason: "multiple_matches", prompt: "请选择要办理的订单",
    options: [option, { ...option, order_id: "order-B", option_id: "second", specs_summary: "白色" }] };
  const { stream } = await mount([{ event: "task_stack_update", data: { active_frame_id: "frame", disambiguation: card,
    task_stack: [], pending_service_tasks: [], visual_evidence: [] } }]);
  await act(async () => sendText("查物流"));
  const choice = screen.getByRole("button", { name: /order-B/ });
  expect(choice).toHaveTextContent("白色");
  expect(choice).toHaveTextContent("已签收");
  expect(choice).toHaveTextContent(formatCents(4350));
  await act(async () => fireEvent.click(choice));
  expect(stream.mock.calls.at(-1)?.[0].message).toBe("order-B");
});

it("shows authoritative amounts, confirms locally in a dialog and retains the receipt on later turns", async () => {

  const { stream } = await mount([{ event: "checkout_draft", data: { draft } }]);
  await act(async () => sendText("请配单"));
  const network = vi.fn(() => { throw new Error("确认不应请求后端"); });
  vi.stubGlobal("fetch", network);
  fireEvent.click(screen.getByRole("button", { name: "买家确认下单支付" }));
  const detail = within(screen.getByRole("dialog", { name: "买家自主确认下单" }));
  for (const text of ["draft-real-quote", "蓝色耳机", "春季满减", "春日券", "通用券", "会员", "收回优惠"]) {
    expect(detail.getByText(text, { exact: false })).toBeInTheDocument();
  }
  for (const amount of [12345, 12000]) expect(detail.getAllByText(formatCents(amount), { exact: false }).length).toBeGreaterThan(0);
  expect(detail.getByText("+" + formatCents(5))).toBeInTheDocument();
  fireEvent.click(detail.getByRole("button", { name: "取消" }));
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "买家确认下单支付" }));
  fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "确认模拟下单" }));
  expect(screen.getByText(/买家已自行确认模拟下单/)).toBeInTheDocument();
  expect(network).not.toHaveBeenCalled();
  expect(stream).toHaveBeenCalledTimes(1);
  stream.mockImplementationOnce(async function* (body) { yield { event: "done", data: { session_id: body.session_id, ownership_state: "AI_ACTIVE" } }; });
  await act(async () => sendText("谢谢"));
  expect(screen.getByText(/买家已自行确认模拟下单/)).toBeInTheDocument();
});

it("shows the verified alternatives from a failed sales draft without offering checkout", async () => {
  await mount([{ event: "tool_call_result", data: { subtask_id: "sales", domain: "sales", stage: "execute",
    result: { ok: false, tool_name: "prepare_checkout_draft", error_code: "INSUFFICIENT_STOCK", risk_level: "read",
      facts: { out_of_stock_items: [shortage] } } } }]);
  await act(async () => sendText("要蓝色"));
  expect(within(screen.getByRole("region", { name: "买家视图" })).getByText(/珍珠白/)).toHaveTextContent("white");
  expect(screen.queryByRole("button", { name: "买家确认下单支付" })).not.toBeInTheDocument();
});

it("wakes a buyer notification into a fresh session without resetting data and continues there", async () => {
  const { stream, reset, messages, notes } = await mount();
  const note = { notification_id: "unread", event_id: "refund", task_id: "case", session_id: "previous",
    user_id: user, audience: "buyer" as const, message: "退款已经到账", created_at: run.anchor_time };
  notes.mockResolvedValueOnce([note, { ...note, notification_id: "read", message: "已读通知", read_at: run.anchor_time },
    { ...note, notification_id: "other", user_id: "another", message: "他人通知" }]).mockResolvedValue([]);
  await act(async () => sendText("旧会话内容"));
  expect(screen.queryByText("已读通知")).not.toBeInTheDocument();
  expect(screen.queryByText("他人通知")).not.toBeInTheDocument();
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "基于此进度续办（新会话）" })));
  const request = stream.mock.calls.at(-1)?.[0];
  expect(request).toMatchObject({ wakeup_notification_id: "unread", user_id: user });
  expect(request!.session_id).not.toBe(run.session_id);
  expect(screen.getByTitle(request!.session_id)).toBeInTheDocument();
  expect(reset).toHaveBeenCalledTimes(1);
  expect(screen.queryByText("旧会话内容")).not.toBeInTheDocument();
  await waitFor(() => expect(messages.mock.calls.at(-1)?.[0]).toBe(request!.session_id));
  expect(screen.queryByText(note.message, { exact: true })).not.toBeInTheDocument();
  await act(async () => sendText("继续查询"));
  expect(stream.mock.calls.at(-1)?.[0]).toMatchObject({ session_id: request!.session_id, message: "继续查询" });
  expect(stream.mock.calls.at(-1)?.[0]).not.toHaveProperty("wakeup_notification_id");
});

it.each([
  { mime: "image/jpeg", size: 5 * 1024 * 1024, kind: "damaged_product", offline: false },
  { mime: "image/webp", size: 16, kind: "order_screenshot", offline: true },
])("accepts $mime at its declared size and offers only supported hints", async ({ mime, size, kind, offline }) => {
  const { stream } = await mount([], offline);
  const name = "upload";
  fireEvent.change(screen.getByLabelText("上传图片"), { target: { files: [new File([new Uint8Array(size)], name, { type: mime })] } });
  const hints = await screen.findByLabelText(name + " 的图片类型");
  expect(within(hints).queryByRole("option", { name: "订单截图" }) !== null).toBe(offline);
  fireEvent.change(hints, { target: { value: kind } });
  await act(async () => sendText("核对附件"));
  const image = stream.mock.calls[0]?.[0].attachments?.[0];
  expect(image?.mime_type).toBe(mime);
  expect(image?.kind_hint).toBe(kind);
  expect(image?.data_base64.length).toBe(4 * Math.ceil(size / 3));
});

it("labels a locked waiting reply as a system message and keeps the earlier AI reply attributed to AI", async () => {
  const { stream, messages } = await mount();
  await act(async () => sendText("之前的对话"));
  messages.mockResolvedValue({ session_id: run.session_id, user_id: user, ownership_version: 3, ownership_state: "HUMAN_OWNED" });
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "刷新消息与进度" })));
  stream.mockImplementationOnce(async function* (body) {
    yield { event: "token", data: { text: "已转交坐席" } };
    yield { event: "done", data: { session_id: body.session_id, ownership_state: "HUMAN_OWNED" } };
  });
  await act(async () => sendText("还在吗"));
  expect(screen.getByText("已转交坐席").closest("li")).toHaveTextContent("系统");
  expect(screen.getByText("已收到").closest("li")).toHaveTextContent("AI 客服");
});
