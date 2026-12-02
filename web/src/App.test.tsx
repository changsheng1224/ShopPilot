import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import sample from "../../tests/fixtures/workbench_contract_samples.json";
import { App } from "./App";
import { createApi } from "./lib/api";
import { useWorkbench, WorkbenchProvider } from "./state/workbenchStore";
import { DemoPresetId, DemoResetResponse } from "./types/workbench";

it("opens read-only, resets on selection, displays the real session and switches both right-hand tabs", async () => {
  const api = createApi();
  const run = DemoResetResponse.parse(sample.reset);
  vi.spyOn(api, "presets").mockResolvedValue(DemoPresetId.options.map(preset_id => ({ ...run.preset, preset_id })));
  const reset = vi.spyOn(api, "reset").mockResolvedValueOnce(run).mockResolvedValueOnce({ ...run, session_id: "fresh-session" });
  vi.spyOn(api, "messages").mockResolvedValue({ ...sample.messages, ownership_state: "PENDING_HANDOFF", ownership_version: 2 });
  vi.spyOn(api, "queue").mockResolvedValue([{ session_id: run.session_id, user_id: "buyer", ownership_version: 2,
    ownership_state: "PENDING_HANDOFF", updated_at: run.anchor_time }]);
  vi.spyOn(api, "notifications").mockResolvedValue([{ notification_id: "note", audience: "buyer", task_id: "task", event_id: "event",
    user_id: "buyer", message: "签收通知", created_at: run.anchor_time }]);
  vi.spyOn(api, "snapshot").mockResolvedValue(run.snapshot);
  function SyncAction() {
    const { syncLiveState } = useWorkbench();
    return <button onClick={() => void syncLiveState()}>同步测试事件</button>;
  }
  render(<WorkbenchProvider client={api}><App /><SyncAction /></WorkbenchProvider>);
  const preset = await screen.findByRole("button", { name: "护栏防御" });
  expect(within(screen.getByRole("navigation", { name: "演练剧本" })).getAllByRole("button")).toHaveLength(6);
  expect(reset).not.toHaveBeenCalled();
  expect(screen.getByRole("button", { name: /重置当前剧本/ })).toBeDisabled();
  fireEvent.click(preset);
  expect(await screen.findByText("离线脚本")).toBeInTheDocument();
  expect(screen.getByTitle(run.session_id)).toBeInTheDocument();
  expect(screen.getByText(run.preset.goal_summary)).toBeInTheDocument();
  fireEvent.click(screen.getByText("同步测试事件"));
  expect(await screen.findByLabelText("1 个待处理交接")).toBeInTheDocument();
  expect(screen.getByLabelText("1 条未读事件")).toBeInTheDocument();
  const desk = screen.getByRole("tab", { name: /人工坐席/ });
  fireEvent.click(desk);
  expect(desk).toHaveAttribute("aria-selected", "true");
  expect(within(screen.getByRole("tabpanel")).getByRole("region", { name: "人工接管队列" })).toBeInTheDocument();
  fireEvent.keyDown(desk, { key: "Home" });
  expect(screen.getByRole("tab", { name: "架构透视" })).toHaveFocus();
  await act(async () => fireEvent.click(screen.getByRole("button", { name: /重置当前剧本/ })));
  expect(screen.getByTitle("fresh-session")).toBeInTheDocument();
  expect(screen.queryByLabelText("1 条未读事件")).not.toBeInTheDocument();
});
