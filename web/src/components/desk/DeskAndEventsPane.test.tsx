import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import sample from "../../../../tests/fixtures/workbench_contract_samples.json";
import records from "../../../../tests/fixtures/workbench_desk_samples.json";
import { App } from "../../App";
import { createApi } from "../../lib/api";
import { WorkbenchProvider } from "../../state/workbenchStore";
import * as w from "../../types/workbench";

const pending = w.DeskQueueItem.parse(records.pending);
const owned = w.DeskQueueItem.parse({ ...pending, ...records.owned });
const reply = w.SessionMessageDTO.parse(records.reply);
const audit = w.DeskDecisionResponse.parse(records.decision);
const signed = w.BusinessEventResult.parse(records.signed);
const base = w.DemoResetResponse.parse(sample.reset);
const run = { ...base, session_id: pending.session_id, snapshot: { ...base.snapshot,
  after_sales: records.after_sales, shipments: records.shipments } };
const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
async function click(name: string) {
  await act(async () => { fireEvent.click(screen.getByRole("button", { name })); });
}
async function open(queue: w.DeskQueueItem[] = []) {
  const api = createApi();
  vi.spyOn(api, "presets").mockResolvedValue([run.preset]);
  vi.spyOn(api, "reset").mockResolvedValue(run);
  const list = vi.spyOn(api, "queue").mockResolvedValue(queue);
  const messages = vi.spyOn(api, "messages").mockResolvedValue({ session_id: run.session_id, user_id: "buyer",
    ownership_version: 1, ownership_state: "AI_ACTIVE", messages: [] });
  const notes = vi.spyOn(api, "notifications").mockResolvedValue([]);
  const db = vi.spyOn(api, "snapshot").mockResolvedValue(run.snapshot);
  render(<WorkbenchProvider client={api}><App /></WorkbenchProvider>);
  await screen.findByRole("button", { name: "护栏防御" });
  await click("护栏防御");
  fireEvent.click(screen.getByRole("tab", { name: /人工坐席/ }));
  await click("刷新队列与进度");
  return { api, list, messages, notes, db };
}

it("claims with the listed version and synchronizes human replies, audited approval and release", async () => {
  const { api, list, messages } = await open([pending]);
  const claim = vi.spyOn(api, "claim").mockResolvedValue(owned);
  list.mockResolvedValue([owned]);
  messages.mockResolvedValue({ ...owned, messages: [] });
  await click("认领接管");
  expect(claim.mock.calls[0]?.slice(0, 2)).toEqual([pending.session_id, { human_agent_id: "agent-demo", expected_version: pending.ownership_version }]);
  const send = vi.spyOn(api, "reply").mockResolvedValue(reply);
  messages.mockResolvedValue({ ...owned, messages: [reply] });
  change("人工回复", reply.content);
  await click("发送人工回复");
  expect(send.mock.calls[0]?.slice(0, 2)).toEqual([owned.session_id, { human_agent_id: "agent-demo", message: reply.content }]);
  expect(within(screen.getByRole("region", { name: "买家视图" })).getByText(reply.content)).toBeInTheDocument();
  const decide = vi.spyOn(api, "decide").mockResolvedValue(audit);
  change("审批理由", "商品货损已核对");
  change("对客说明", "已按订单核准");
  change("特批退款金额（元）", "350.001");
  expect(screen.getByRole("button", { name: "特批通过" })).toBeDisabled();
  change("特批退款金额（元）", "350.00");
  await click("特批通过");
  expect(decide.mock.calls[0]?.slice(0, 2)).toEqual([owned.session_id, { human_agent_id: "agent-demo", decision: "approve",
    approved_refund_cents: 35000, reason: "商品货损已核对", message_to_buyer: "已按订单核准" }]);
  expect(screen.getByText(audit.approval_id)).toBeInTheDocument();
  expect(screen.getByText(/人工客服已接管 · AI 已锁定/)).toBeInTheDocument();
  decide.mockResolvedValue({ ...audit, decision: "return_to_ai", ownership_state: "AI_ACTIVE" });
  list.mockResolvedValue([]);
  messages.mockResolvedValue({ ...owned, ownership_version: owned.ownership_version + 1, ownership_state: "AI_ACTIVE", messages: [reply] });
  change("审批理由", "继续受理");
  await click("交回 AI 续办");
  expect(decide.mock.calls[1]?.[1]).toEqual({ human_agent_id: "agent-demo", reason: "继续受理", decision: "return_to_ai" });
  expect(screen.queryByText(/AI 已锁定/)).not.toBeInTheDocument();
});

it("uses the selected queue row, refreshes on conflict and keeps the left buyer's identity", async () => {
  const other = { ...pending, session_id: "other-session", user_id: "other-buyer", ownership_version: 8,
    messages: [{ ...reply, session_id: "other-session", content: "另一会话的人工消息" }] };
  const { api, list, messages } = await open([pending, other]);
  change("队列会话", other.session_id);
  fireEvent.click(screen.getByText("所选会话消息"));
  expect(screen.getByRole("list", { name: "所选会话消息" })).toHaveTextContent("另一会话的人工消息");
  expect(within(screen.getByRole("region", { name: "买家视图" })).queryByText("另一会话的人工消息")).not.toBeInTheDocument();
  const claim = vi.spyOn(api, "claim").mockRejectedValue(new Error("已被其他坐席认领"));
  list.mockResolvedValue([pending, { ...other, ownership_state: "HUMAN_OWNED", assigned_human_id: "another", ownership_version: 9 }]);
  await click("认领接管");
  expect(claim.mock.calls[0]?.slice(0, 2)).toEqual([other.session_id, { human_agent_id: "agent-demo", expected_version: 8 }]);
  expect(screen.getByText("已被其他坐席认领")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "发送人工回复" })).toBeDisabled();
  expect(messages.mock.calls.at(-1)?.slice(0, 2)).toEqual([run.session_id, "buyer"]);
  expect(screen.getByTitle(run.session_id)).toBeInTheDocument();
});

it("publishes eligible snapshot targets, refreshes buyer notifications and replays the identical request", async () => {
  const { api, notes, db } = await open();
  const publish = vi.spyOn(api, "publish").mockResolvedValueOnce(signed).mockResolvedValueOnce(w.BusinessEventResult.parse(records.replay));
  const row = records.after_sales["returning-buds"];
  notes.mockResolvedValue([signed.notification!]);
  db.mockResolvedValue({ ...run.snapshot, after_sales: { "returning-buds": { ...row, status: "RECEIVED" },
    "new-exchange": { ...row, after_sales_id: "new-exchange", after_sales_type: "EXCHANGE", status: "APPLIED" } } });
  await click("模拟退货包裹签收");
  const request = publish.mock.calls[0]?.[0];
  expect(request).toMatchObject({ event_type: "RETURN_PARCEL_SIGNED", after_sales_id: "returning-buds" });
  expect(request?.event_id).toBeTruthy();
  expect(screen.getByRole("region", { name: "买家进度通知" })).toHaveTextContent(signed.notification!.message);
  expect(screen.getByRole("group", { name: "事件回执" })).toHaveTextContent(/ACTIVE.*APPLIED.*RECEIVED.*PENDING/);
  expect(screen.getByRole("button", { name: "模拟退货包裹签收" })).toBeDisabled();
  await click("重放上次事件");
  expect(publish.mock.calls[1]?.[0]).toEqual(request);
  expect(screen.getByRole("group", { name: "事件回执" })).toHaveTextContent("replayed: true");
  publish.mockResolvedValue(signed);
  await click("模拟退款到账");
  expect(publish.mock.calls[2]?.[0]).toMatchObject({ event_type: "REFUND_CREDITED", refund_cents: row.refund_cents });
  expect(publish.mock.calls[2]?.[0].event_id).not.toBe(request?.event_id);
  await click("模拟商家审核通过");
  expect(publish.mock.calls[3]?.[0]).toMatchObject({ event_type: "MERCHANT_APPROVED", after_sales_id: "new-exchange" });
  change("物流异常类型", "damaged");
  await click("模拟物流异常");
  expect(publish.mock.calls[4]?.[0]).toMatchObject({ event_type: "LOGISTICS_EXCEPTION", tracking_no: "outbound-track", order_id: "parcel", anomaly: "damaged" });
});

it("rejects with a customer note and resolves without reusing approval-only fields", async () => {
  const { api, list, messages } = await open([owned]);
  const decide = vi.spyOn(api, "decide").mockResolvedValue({ ...audit, decision: "reject" });
  change("审批理由", "凭证不符"); change("对客说明", "请补充货损凭证。"); change("特批退款金额（元）", "200.00");
  await click("拒绝申请");
  expect(decide.mock.calls[0]?.[1]).toEqual({
    human_agent_id: "agent-demo", decision: "reject", reason: "凭证不符", message_to_buyer: "请补充货损凭证。",
  });
  decide.mockResolvedValue({ ...audit, decision: "resolve", ownership_state: "RESOLVED" });
  list.mockResolvedValue([]); messages.mockResolvedValue({ ...owned, ownership_state: "RESOLVED", ownership_version: 4 });
  change("审批理由", "已处理完毕"); await click("办结会话");
  expect(decide.mock.calls[1]?.[1]).toEqual({ human_agent_id: "agent-demo", decision: "resolve", reason: "已处理完毕" });
  expect(screen.getByRole("button", { name: "发送" })).toBeDisabled();
  expect(screen.queryByRole("button", { name: "认领接管" })).not.toBeInTheDocument();
});

it("applies in-memory credentials only to their respective desk and event requests", async () => {
  const { api, list } = await open([pending]);
  const save = vi.spyOn(Storage.prototype, "setItem");
  const fetcher = vi.spyOn(globalThis, "fetch").mockImplementation(async input =>
    Response.json(String(input).endsWith("/claim") ? owned : signed));
  fireEvent.click(screen.getByText("本地凭证"));
  change("Desk Token", "test-desk"); change("Event Token", "test-event"); await click("应用凭证并刷新");
  list.mockResolvedValue([owned]); await click("认领接管");
  await click("模拟退货包裹签收");
  expect(fetcher.mock.calls.map(([url, init]) => [String(url), new Headers(init?.headers).get("X-ShopPilot-Desk-Token"),
    new Headers(init?.headers).get("X-ShopPilot-Event-Token")])).toEqual([
    [`/api/desk/${pending.session_id}/claim`, "test-desk", null], ["/api/events/business", null, "test-event"],
  ]);
  fetcher.mockResolvedValueOnce(Response.json({ status: "ok", db_connected: true, schema_version: null }));
  await api.health();
  expect(new Headers(fetcher.mock.lastCall?.[1]?.headers).has("X-ShopPilot-Desk-Token")).toBe(false);
  expect(new Headers(fetcher.mock.lastCall?.[1]?.headers).has("X-ShopPilot-Event-Token")).toBe(false);
  expect(save).not.toHaveBeenCalled();
});
