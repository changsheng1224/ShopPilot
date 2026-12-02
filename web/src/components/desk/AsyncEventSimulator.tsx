import { useState } from "react";
import { useWorkbench } from "../../state/workbenchStore";
import { AfterSalesDTO, ShipmentAnomaly, ShipmentDTO, formatCents,
  type BusinessEventRequest, type BusinessEventResult, type BusinessEventType } from "../../types/workbench";
import { Card } from "../ui/Primitives";

const actions = {
  RETURN_PARCEL_SIGNED: "模拟退货包裹签收", REFUND_CREDITED: "模拟退款到账",
  MERCHANT_APPROVED: "模拟商家审核通过", LOGISTICS_EXCEPTION: "模拟物流异常",
} satisfies Record<BusinessEventType, string>;

function eligible(caseRow: AfterSalesDTO, type: BusinessEventType) {
  if (type === "RETURN_PARCEL_SIGNED") return caseRow.status === "RETURNING";
  if (type === "MERCHANT_APPROVED") return caseRow.status === "APPLIED";
  return type === "REFUND_CREDITED" && ((caseRow.after_sales_type === "RETURN_REFUND" && caseRow.status === "RECEIVED")
    || (caseRow.after_sales_type === "REFUND_ONLY" && caseRow.status === "APPROVED"));
}

export function AsyncEventSimulator() {
  const { state, api, deskOperation, deskBusy } = useWorkbench();
  const [selection, select] = useState<Partial<Record<BusinessEventType, string>>>({});
  const [anomaly, setAnomaly] = useState<ShipmentAnomaly>("delayed");
  const [detail, setDetail] = useState("");
  const [last, setLast] = useState<BusinessEventRequest | null>(null);
  const [receipt, setReceipt] = useState<BusinessEventResult | null>(null);
  const [error, setError] = useState("");
  const cases = Object.values(state.snapshot.after_sales ?? {}).flatMap(row => {
    const parsed = AfterSalesDTO.safeParse(row);
    return parsed.success ? [parsed.data] : [];
  });
  const shipments = Object.values(state.snapshot.shipments ?? {}).flatMap(row => {
    const parsed = ShipmentDTO.safeParse(row);
    return parsed.success && parsed.data.status === "in_transit" ? [parsed.data] : [];
  });
  async function publish(request: BusinessEventRequest) {
    setLast(request); setError(""); setReceipt(null);
    try { setReceipt(await deskOperation(signal => api.publish(request, signal))); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "推送事件失败。"); }
  }
  function submit(event_type: BusinessEventType, fields: Partial<BusinessEventRequest>) {
    if (!state.session) return;
    void publish({ event_id: crypto.randomUUID(), event_type, occurred_at: state.session.anchor_time,
      ...(detail.trim() ? { detail: detail.trim() } : {}), ...fields });
  }
  const task = receipt?.service_task;
  return <Card title="异步业务事件">
    <label>事件说明<input value={detail} onChange={e => setDetail(e.target.value)} placeholder="选填" /></label>
    <fieldset disabled={deskBusy}>
      {Object.entries(actions).map(([key, label]) => {
        const type = key as BusinessEventType;
        const isShipment = type === "LOGISTICS_EXCEPTION";
        const options = isShipment ? shipments.map(row => row.tracking_no)
          : cases.filter(row => eligible(row, type)).map(row => row.after_sales_id);
        const id = options.find(value => value === selection[type]) ?? options[0];
        const target = cases.find(row => row.after_sales_id === id);
        const parcel = shipments.find(row => row.tracking_no === id);
        return <div className="event-action" key={type}>
          <label>{label.replace("模拟", "")}目标<select value={id ?? ""} disabled={!id} onChange={e => select({ ...selection, [type]: e.target.value })}>
            {!id && <option value="">无符合条件的记录</option>}{options.map(value => <option key={value}>{value}</option>)}
          </select></label>
          {isShipment ? <label>物流异常类型<select value={anomaly} onChange={e => setAnomaly(ShipmentAnomaly.parse(e.target.value))}>
            {ShipmentAnomaly.options.map(value => <option key={value}>{value}</option>)}</select></label> :
            target && <small>{target.order_id} · {formatCents(target.refund_cents)}{target.return_tracking_no && " · " + target.return_tracking_no}</small>}
          <button disabled={!id} onClick={() => {
            if (isShipment && parcel) submit(type, { order_id: parcel.order_id, tracking_no: parcel.tracking_no, anomaly });
            else if (target) submit(type, { order_id: target.order_id, after_sales_id: target.after_sales_id,
              ...(type === "REFUND_CREDITED" ? { refund_cents: target.refund_cents } : {}) });
          }}>{label}</button>
        </div>;
      })}
      <button disabled={!last} onClick={() => last && void publish(last)}>重放上次事件</button>
    </fieldset>
    {error && <p className="field-error" role="alert">{error}</p>}
    {receipt && <div className="desk-receipt" role="group" aria-label="事件回执">
      <strong>事件回执</strong> <code>{receipt.event_id}</code><p>replayed: {String(receipt.replayed)}</p>
      {task && <><p>{task.task_id} · {task.summary}</p><dl>
        {Object.entries({ 会话: task.conversation_state, 申请: task.application_state, 履约: task.fulfillment_state, 结算: task.settlement_state })
          .map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl></>}
      {receipt.notification && <p>通知编号 <code>{receipt.notification.notification_id}</code></p>}
    </div>}
  </Card>;
}
