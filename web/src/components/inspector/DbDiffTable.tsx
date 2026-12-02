import { useState } from "react";
import type { JsonValue, Snapshot, SnapshotDiff } from "../../types/workbench";
import { Card } from "../ui/Primitives";

function cell(value: JsonValue | undefined) {
  if (value === undefined) return "—";
  return typeof value === "string" ? value : JSON.stringify(value);
}

function DiffSection({ title, diff, waiting }: { title: string; diff: SnapshotDiff | null; waiting: string }) {
  return <section aria-label={title} className="diff-section">
    <h4>{title}</h4>
    {!diff || !Object.keys(diff).length ? <p>{diff ? "无字段变更。" : waiting}</p> :
      Object.entries(diff).map(([table, rows]) => <section className="diff-group" key={table}><h5>{table}</h5>
        {Object.entries(rows).map(([id, { operation, fields }]) => <div key={id}>
          <div className="diff-key"><code>{id}</code><span className={"operation op-" + operation}>{operation}</span></div>
          {Object.keys(fields).length > 0 && <div className="ledger-scroll"><table className="diff-values">
            <thead><tr><th>字段</th><th>变更前</th><th>变更后</th></tr></thead>
            <tbody>{Object.entries(fields).map(([name, change]) => <tr key={name}>
              <th scope="row">{name}</th><td>{cell(change.before)}</td><td>{cell(change.after)}</td>
            </tr>)}</tbody></table></div>}
        </div>)}</section>)}
  </section>;
}

const stages = { conversation_state: "会话", application_state: "申请", fulfillment_state: "履约", settlement_state: "结算" };
function TaskStages({ id, row }: { id: string; row: Record<string, JsonValue> }) {
  return <div role="group" aria-label={"服务任务 " + id} className="task-stages">
    <code>{id}</code><dl>{Object.entries(stages).map(([field, label]) =>
      <div key={field}><dt>{label}</dt><dd>{cell(row[field])}</dd></div>)}</dl>
  </div>;
}

function SnapshotRows({ snapshot }: { snapshot: Snapshot }) {
  const [selection, select] = useState("orders");
  const tables = Object.keys(snapshot).sort();
  const name = tables.includes(selection) ? selection : tables[0];
  if (!name) return <p>暂无权威快照。</p>;
  const rows = Object.entries(snapshot[name] ?? {});
  const tasks = Object.entries(snapshot.service_tasks ?? {});
  return <>
    <div className="snapshot-head"><label>快照表 <select aria-label="快照表" value={name} onChange={e => select(e.target.value)}>
      {tables.map(table => <option key={table}>{table}</option>)}</select></label><small>{rows.length} 行</small></div>
    {!rows.length && <p>当前表无记录。</p>}
    {rows.map(([key, row]) => {
      const linked = name === "after_sales" ? tasks.filter(([, task]) => task.after_sales_id === key) : [];
      return <div className="snapshot-row" key={name + ":" + key}>
        {name === "service_tasks" && <TaskStages id={key} row={row} />}
        {name === "after_sales" && <div role="group" aria-label={"售后单 " + key}>
          <div className="frame-line"><code>{key}</code><span>售后状态</span><strong>{cell(row.status)}</strong></div>
          {linked.length ? linked.map(([id, task]) => <TaskStages key={id} id={id} row={task} />) : <p>无关联任务</p>}
        </div>}
        <details><summary>{name === "after_sales" || name === "service_tasks" ? "查看全部字段" : key}</summary>
          <dl>{Object.entries(row).map(([field, value]) =>
            <div key={field}><dt>{field}</dt><dd>{cell(value)}</dd></div>)}</dl></details>
      </div>;
    })}
  </>;
}

export function DbDiffTable({ snapshot, turnDiff, refreshDiff }: {
  snapshot: Snapshot; turnDiff: SnapshotDiff | null; refreshDiff: SnapshotDiff | null;
}) {
  return <Card title="权威数据库">
    <DiffSection title="本轮 SSE 变更" diff={turnDiff} waiting="等待本轮数据库事件。" />
    <DiffSection title="刷新间变更" diff={refreshDiff} waiting="等待下一次快照刷新。" />
    <h4>当前快照</h4><SnapshotRows snapshot={snapshot} />
  </Card>;
}
