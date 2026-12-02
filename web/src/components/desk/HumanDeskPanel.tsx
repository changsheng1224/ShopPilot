import { useState } from "react";
import { useWorkbench } from "../../state/workbenchStore";
import { formatCents, type DeskDecisionResponse, type DeskQueueItem, type HandoffPackage, type HumanDecision } from "../../types/workbench";
import { Card, StatusBadge } from "../ui/Primitives";

function PackageDetails({ packet }: { packet: HandoffPackage }) {
  const sections = [
    ["绑定实体", packet.bound_entities], ["任务帧", packet.task_frames], ["订单快照", packet.order_snapshots],
    ["物流快照", packet.shipment_snapshots], ["命中政策", packet.policy_hits], ["证据", packet.evidence_items],
    ["待裁决事项", packet.pending_decision], ["处置建议", packet.suggested_actions],
  ] as const;
  return <article className="handoff-packet" aria-label="交接资料">
    <strong>{packet.reason_code}</strong><p>{packet.customer_summary}</p>
    <small>交接编号 <code>{packet.handoff_id}</code> · {packet.created_at}</small>
    <p>{packet.deterministic_fallback ? "规则生成建议" : "模型生成建议"}</p>
    {sections.map(([label, value]) => <details key={label}><summary>{label}</summary>
      {value == null || (Array.isArray(value) && !value.length) ? <p>无</p> : <pre>{JSON.stringify(value, null, 2)}</pre>}
    </details>)}
  </article>;
}

function refundCents(text: string): number | null {
  const matched = /^(\d+)(?:\.(\d{1,2}))?$/.exec(text.trim());
  if (!matched) return null;
  const amount = Number(matched[1] + (matched[2] ?? "").padEnd(2, "0"));
  return Number.isSafeInteger(amount) ? amount : null;
}

function DeskActions({ row, actor, onAudit }: {
  row: DeskQueueItem; actor: string; onAudit: (audit: DeskDecisionResponse) => void;
}) {
  const { api, deskOperation, deskBusy } = useWorkbench();
  const [message, setMessage] = useState("");
  const [reason, setReason] = useState("");
  const [amount, setAmount] = useState("");
  const [customerNote, setNote] = useState("");
  const [error, setError] = useState("");
  const staff = actor.trim();
  const canAct = row.ownership_state === "HUMAN_OWNED" && row.assigned_human_id === staff && !!staff;
  const cents = refundCents(amount);
  async function submit(action: (signal: AbortSignal) => Promise<void>) {
    setError("");
    try { await deskOperation(action); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "坐席操作失败。"); }
  }
  function decide(decision: HumanDecision) {
    if (!reason.trim() || !canAct || (decision === "approve" && cents === null)) return;
    void submit(async signal => {
      const reply = await api.decide(row.session_id, {
        human_agent_id: staff, decision, reason: reason.trim(),
        ...(decision === "approve" && cents !== null ? { approved_refund_cents: cents } : {}),
        ...((decision === "approve" || decision === "reject") && customerNote.trim() ? { message_to_buyer: customerNote.trim() } : {}),
      }, signal);
      onAudit(reply);
      setReason(""); setAmount(""); setNote("");
    });
  }
  return <>
    {error && <p className="field-error" role="alert">{error}</p>}
    {row.ownership_state === "PENDING_HANDOFF" && <button className="desk-primary" disabled={!staff || deskBusy}
      onClick={() => void submit(async signal => { await api.claim(row.session_id, { human_agent_id: staff, expected_version: row.ownership_version }, signal); })}>认领接管</button>}
    {row.ownership_state === "HUMAN_OWNED" && <fieldset disabled={!canAct || deskBusy}>
      <label>人工回复<textarea value={message} onChange={e => setMessage(e.target.value)} /></label>
      <button disabled={!message.trim()} onClick={() => void submit(async signal => {
        await api.reply(row.session_id, { human_agent_id: staff, message: message.trim() }, signal);
        setMessage("");
      })}>发送人工回复</button>
      <label>审批理由<textarea value={reason} onChange={e => setReason(e.target.value)} /></label>
      <label>对客说明<input value={customerNote} onChange={e => setNote(e.target.value)} placeholder="通过或拒绝时可填写" /></label>
      <label>特批退款金额（元）<input inputMode="decimal" value={amount} onChange={e => setAmount(e.target.value)} placeholder="0.00" /></label>
      {amount && cents === null && <p className="field-error">请输入非负金额，最多两位小数。</p>}
      <div className="desk-buttons">
        <button className="desk-primary" disabled={!reason.trim() || cents === null} onClick={() => decide("approve")}>特批通过</button>
        <button disabled={!reason.trim()} onClick={() => decide("reject")}>拒绝申请</button>
        <button disabled={!reason.trim()} onClick={() => decide("return_to_ai")}>交回 AI 续办</button>
        <button disabled={!reason.trim()} onClick={() => decide("resolve")}>办结会话</button>
      </div>
    </fieldset>}
  </>;
}

export function HumanDeskPanel() {
  const { state, turn, deskBusy } = useWorkbench();
  const [selection, select] = useState("");
  const [agent, setAgent] = useState("agent-demo");
  const [audit, setAudit] = useState<DeskDecisionResponse | null>(null);
  const current = state.session?.session_id;
  const row = state.queue.find(item => item.session_id === selection)
    ?? state.queue.find(item => item.session_id === current) ?? state.queue[0];
  const livePacket = state.ownership === "PENDING_HANDOFF" ? turn.handoff?.handoff : null;
  const packet = row?.handoff ?? ((!row || row.session_id === current) ? livePacket : null);
  return <Card title="人工接管队列">
    <label>坐席 ID<input value={agent} disabled={deskBusy} onChange={e => setAgent(e.target.value)} /></label>
    {row && <><label>队列会话<select value={row.session_id} disabled={deskBusy} onChange={e => select(e.target.value)}>
      {state.queue.map(item => <option key={item.session_id} value={item.session_id}>
        {item.session_id === current ? "当前买家 · " : ""}{item.user_id} · {item.session_id} · {item.ownership_state}</option>)}
    </select></label><div className="desk-meta"><StatusBadge tone={row.ownership_state === "PENDING_HANDOFF" ? "pending" : "active"}>
      {row.ownership_state}</StatusBadge> 版本 {row.ownership_version} {row.assigned_human_id && " · 坐席 " + row.assigned_human_id}</div></>}
    {row && row.session_id !== current && <details><summary>所选会话消息</summary>
      {row.messages?.length ? <ol aria-label="所选会话消息">{row.messages.map(message =>
        <li key={message.message_id}><strong>{message.sender_id}</strong> · {message.content}</li>)}</ol> : <p>暂无消息。</p>}
    </details>}
    {row?.unread_notifications?.map(note => <p key={note.notification_id}>{note.message}</p>)}
    {packet && <PackageDetails packet={packet} />}
    {!row && <p>{packet ? "等待载入队列版本…" : "当前没有待接管或已接管的会话。"}</p>}
    {row && <DeskActions key={row.session_id} row={row} actor={agent} onAudit={setAudit} />}
    {audit && <div className="desk-receipt" role="status">
      <strong>裁决审计</strong><p><code>{audit.approval_id}</code></p>
      <p>{audit.session_id} · {audit.human_agent_id} · {audit.decision} · {audit.ownership_state}</p>
      <p>{audit.reason}{audit.approved_refund_cents != null && " · " + formatCents(audit.approved_refund_cents)}</p>
    </div>}
  </Card>;
}
