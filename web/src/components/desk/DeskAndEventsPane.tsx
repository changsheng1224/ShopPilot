import { useState } from "react";
import { useWorkbench } from "../../state/workbenchStore";
import { EmptyState } from "../ui/Primitives";
import { AsyncEventSimulator } from "./AsyncEventSimulator";
import { HumanDeskPanel } from "./HumanDeskPanel";
import "./desk.css";

export function DeskAndEventsPane() {
  const { state, api, deskBusy, syncLiveState } = useWorkbench();
  const [desk, setDesk] = useState("");
  const [event, setEvent] = useState("");
  if (!state.session) return <EmptyState variant="desk" title="暂无待办">选择演练剧本后可办理人工接管和业务事件。</EmptyState>;
  return <div className="desk-pane">
    <div className="desk-toolbar">
      <details><summary>本地凭证</summary><form onSubmit={e => {
        e.preventDefault(); api.setTokens({ desk, event }); void syncLiveState();
      }}>
        <label>Desk Token<input type="password" autoComplete="off" value={desk} onChange={e => setDesk(e.target.value)} /></label>
        <label>Event Token<input type="password" autoComplete="off" value={event} onChange={e => setEvent(e.target.value)} /></label>
        <button type="submit" disabled={deskBusy}>应用凭证并刷新</button>
      </form></details>
      <button disabled={deskBusy} onClick={() => void syncLiveState()}>刷新队列与进度</button>
    </div>
    <HumanDeskPanel key={"desk-" + state.session.session_id} />
    <AsyncEventSimulator key={"events-" + state.session.session_id} />
  </div>;
}
