import type { FsmTransitionEvent, ToolCallResultEvent } from "../../types/workbench";
import { Card, StatusBadge } from "../ui/Primitives";

function ToolList({ title, names }: { title: string; names: string[] }) {
  return <div role="group" aria-label={title}>
    <h4>{title} <small>{names.length}</small></h4>
    <div className="tool-tags">{names.length
      ? names.map(name => <code key={name}>{name}</code>) : <span>无</span>}</div>
  </div>;
}

export function FsmToolCard({ fsm, tools }: { fsm: FsmTransitionEvent | null; tools: ToolCallResultEvent[] }) {
  return <Card title="状态机与工具">
    {fsm ? <>
      <div className="state-strip" aria-label={fsm.start_state ? "状态跃迁" : "回合状态"}>
        {fsm.start_state && <><code>{fsm.start_state}</code><span aria-hidden="true">→</span></>}
        <strong aria-label="当前状态">{fsm.end_state}</strong>
      </div>
      <div className="domain-strip" aria-label="活跃域">{fsm.active_domains.length
        ? fsm.active_domains.map(domain => <StatusBadge key={domain} tone="active">{domain}</StatusBadge>)
        : <span>本轮未派发子任务</span>}</div>
      <div className="tool-split">
        <ToolList title="允许工具" names={fsm.allowed_tools} /><ToolList title="屏蔽工具" names={fsm.blocked_tools} />
      </div>
    </> : <p>等待本轮状态机事件。</p>}
    <h4>工具调用 <small>{tools.length}</small></h4>
    {tools.length ? <ol className="call-log" aria-label="工具调用">{tools.map(({ subtask_id, domain, stage, result }, index) =>
      <li key={index}>
        <div className="call-head"><code>{result.tool_name}</code><span>{stage}</span>
          <StatusBadge tone={result.ok ? "active" : "danger"}>{result.ok ? "成功" : result.error_code ?? "失败"}</StatusBadge></div>
        <small>{domain} · {subtask_id}</small>
        {result.facts && Object.keys(result.facts).length > 0 && <details><summary>核心事实 · {Object.keys(result.facts).join("、")}</summary>
          <pre>{JSON.stringify(result.facts, null, 2)}</pre></details>}
        {result.detail && <p>{result.detail}</p>}{result.policy_notice && <p>{result.policy_notice}</p>}
      </li>)}</ol> : <p>本轮尚无工具调用。</p>}
  </Card>;
}
