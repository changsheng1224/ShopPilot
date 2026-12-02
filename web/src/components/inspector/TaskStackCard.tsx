import type { TaskFrameSummary, TaskStackUpdateEvent } from "../../types/workbench";
import { Card, StatusBadge } from "../ui/Primitives";

function Frame({ frame, primary }: { frame: TaskFrameSummary; primary: boolean }) {
  const { frame_id, goal, domain, status, fsm_state, binding } = frame;
  const label = primary ? "主活动帧" : status === "suspended" ? "挂起帧" : "任务帧";
  const confirmed = binding.confirmed_by_user === undefined ? "未记录" : binding.confirmed_by_user ? "已确认" : "未确认";
  return <div role="group" aria-label={label + " " + frame_id} className={"task-frame" + (primary ? " primary-frame" : "")}>
    <div className="frame-line"><strong>{label}</strong><code>{frame_id}</code></div>
    <p>{goal}</p>
    <div className="frame-line"><code>{domain}</code><StatusBadge tone={primary ? "active" : "neutral"}>{status}</StatusBadge>
      <code>{fsm_state}</code></div>
    <dl>{Object.entries({ order_id: binding.order_id, item_id: binding.item_id, order_version: binding.order_version,
      binding_source: binding.binding_source, confirmed_by_user: confirmed }).map(([name, value]) =>
      <div key={name}><dt>{name}</dt><dd>{value ?? "—"}</dd></div>)}</dl>
  </div>;
}

export function TaskStackCard({ stack }: { stack: TaskStackUpdateEvent | null }) {
  const primary = stack?.task_stack.find(frame => frame.frame_id === stack.active_frame_id);
  return <Card title="任务状态栈">
    {!stack ? <p>等待本轮状态栈事件。</p> : <>
      {primary && <Frame frame={primary} primary />}
      {!primary && <p>{stack.active_frame_id ? "主活动帧 " + stack.active_frame_id : "本轮无主活动帧"}</p>}
      {stack.task_stack.filter(frame => frame !== primary).map(frame => <Frame key={frame.frame_id} frame={frame} primary={false} />)}
      {stack.visual_evidence.length > 0 && <><h4>视觉证据</h4>
        <ul className="evidence-list">{stack.visual_evidence.map(({ evidence, kind_hint, simulated }) =>
          <li key={evidence.attachment_id}><code>{evidence.attachment_id}</code> · {kind_hint ?? "未指定类型"}
            {simulated && <StatusBadge>模拟</StatusBadge>}
            {evidence.needs_human_review && <StatusBadge tone="pending">待复核</StatusBadge>}
            <p>{[evidence.kind, evidence.damage_summary, evidence.tracking_no, evidence.ambiguity_note].filter(Boolean).join(" · ")}</p>
          </li>)}</ul></>}
    </>}
  </Card>;
}
