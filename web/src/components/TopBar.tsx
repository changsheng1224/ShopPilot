import type { DemoPresetId, OwnershipState } from "../types/workbench";
import { useWorkbench } from "../state/workbenchStore";
import { StatusBadge } from "./ui/Primitives";

const labels: Record<DemoPresetId, string> = {
  compound_parallel: "复合任务", multi_order_stack: "多单切换", guardrail_defense: "护栏防御",
  handoff_approval: "人工特批", async_lifecycle: "异步续办",
};
const owners: Record<OwnershipState, string> = {
  AI_ACTIVE: "AI 接待", PENDING_HANDOFF: "等待接管", HUMAN_OWNED: "人工接待", RESOLVED: "已结束",
};

export function TopBar() {
  const { state, deskBusy, reset, reloadCatalog } = useWorkbench();
  const { session, pending } = state;
  return <header>
    <div className="masthead">
      <div className="brand"><span aria-hidden="true" className="brand-mark" />ShopPilot</div>
      <h1>双视角演示工作台</h1>
      <div className="session-meta" aria-live="polite">
        {session && <><span className="mode">{session.offline_script_active ? "离线脚本" : "在线模式"}</span>
          <code title={session.session_id} aria-label={`会话 ${session.session_id}`}>{session.session_id.slice(0, 12)}</code></>}
        <StatusBadge tone={session ? (state.ownership === "PENDING_HANDOFF" ? "pending" : "active") : "neutral"}>
          {pending ? "正在重置" : session ? owners[state.ownership] : "未开始"}
        </StatusBadge>
      </div>
    </div>
    <nav className="preset-bar" aria-label="演练剧本">
      <span className="nav-label">演练剧本</span>
      <div className="preset-list">
        {state.catalog.map(p => <button key={p.preset_id} className="preset" title={p.title}
          aria-pressed={(pending ?? session?.preset.preset_id) === p.preset_id} disabled={deskBusy || pending !== null}
          onClick={() => void reset(p.preset_id)}>{labels[p.preset_id]}</button>)}
        {state.loadingCatalog && <span role="status">正在加载剧本…</span>}
        {!state.loadingCatalog && !state.catalog.length && <button onClick={reloadCatalog}>重新加载剧本</button>}
      </div>
      <button className="reset-button" disabled={!session || deskBusy || pending !== null}
        onClick={() => session && void reset(session.preset.preset_id)}><span aria-hidden="true">↺</span> 重置当前剧本</button>
    </nav>
  </header>;
}
