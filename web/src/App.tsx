import { useState } from "react";
import { TopBar } from "./components/TopBar";
import { BuyerPane } from "./components/buyer/BuyerPane";
import { EmptyState } from "./components/ui/Primitives";
import { useWorkbench } from "./state/workbenchStore";

export function App() {
  const { state } = useWorkbench();
  const [tab, setTab] = useState<"trace" | "desk">("trace");
  const pending = state.queue.filter(item => item.ownership_state === "PENDING_HANDOFF").length;
  const unread = state.notifications.filter(item => !item.read_at).length;
  return <div className="workbench">
    <TopBar />
    {state.error && <div className="alert" role="alert">{state.error}</div>}
    <main className="panels">
      <BuyerPane />
      <section className="panel telemetry-pane" aria-label="工作台透视">
        <div className="pane-head tabs" role="tablist" aria-label="工作视图">
          {(["trace", "desk"] as const).map(key => <button key={key} id={key + "-tab"} type="button" role="tab"
            aria-selected={tab === key} aria-controls="workspace-view" tabIndex={tab === key ? 0 : -1}
            onKeyDown={e => {
              if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
              e.preventDefault();
              const next = e.key === "Home" ? "trace" : e.key === "End" ? "desk" : tab === "desk" ? "trace" : "desk";
              setTab(next); document.getElementById(next + "-tab")?.focus();
            }} onClick={() => setTab(key)}>
            {key === "trace" ? "架构透视" : "人工坐席与异步事件"}
            {key === "desk" && pending > 0 && <span className="count" aria-label={`${pending} 个待处理交接`}>{pending}</span>}
            {key === "desk" && unread > 0 && <span className="count" aria-label={`${unread} 条未读事件`}>{unread}</span>}
          </button>)}
        </div>
        <div className="pane-body" id="workspace-view" role="tabpanel" aria-labelledby={tab + "-tab"}>
          {tab === "trace" ? <EmptyState variant="trace" title="等待运行轨迹">
            对话开始后，可查看本轮工具调用、护栏决策与数据库变更。
          </EmptyState> : <EmptyState variant="desk" title={pending || unread ? "坐席队列与通知" : "暂无待办"}>
            {pending || unread ? `待处理交接 ${pending} 项，未读通知 ${unread} 条。` : "需要人工接管的会话和买家通知将在这里汇集。"}
          </EmptyState>}
        </div>
      </section>
    </main>
  </div>;
}
