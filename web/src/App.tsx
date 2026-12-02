import { useState } from "react";
import { TopBar } from "./components/TopBar";
import { BuyerPane } from "./components/buyer/BuyerPane";
import { InspectorPane } from "./components/inspector/InspectorPane";
import { DeskAndEventsPane } from "./components/desk/DeskAndEventsPane";
import { useWorkbench } from "./state/workbenchStore";

export function App() {
  const { state } = useWorkbench();
  const [tab, setTab] = useState<"trace" | "desk">("trace");
  const pendingIds = new Set(state.queue.filter(item => item.ownership_state === "PENDING_HANDOFF").map(item => item.session_id));
  if (state.session && state.ownership === "PENDING_HANDOFF") pendingIds.add(state.session.session_id);
  const pending = pendingIds.size;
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
          {tab === "trace" && <InspectorPane />}
          <div hidden={tab !== "desk"}><DeskAndEventsPane /></div>
        </div>
      </section>
    </main>
  </div>;
}
