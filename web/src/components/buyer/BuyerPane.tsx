import { useLayoutEffect, useRef, useState } from "react";
import { useWorkbench } from "../../state/workbenchStore";
import { OutOfStockItem, type DemoPresetInfo, type EntryContext } from "../../types/workbench";
import { Card, EmptyState } from "../ui/Primitives";
import { BuyerComposer } from "./BuyerComposer";
import { BuyerMessageStream } from "./BuyerMessageStream";
import { EntrySwitcher, entryEntity } from "./EntrySwitcher";
import { NotificationBanner } from "./NotificationBanner";
import { StockNotice } from "./CheckoutDraftCard";
import "./buyer.css";

function initialEntry(preset: DemoPresetInfo) {
  const initial = preset.initial_entry_context;
  const entries = preset.available_entries;
  return entries.find(entry => initial && entry.entry_type === initial.entry_type && entryEntity(entry) === entryEntity(initial)
    && (!initial.sku_id || initial.sku_id === entry.sku_id) && (!initial.item_id || initial.item_id === entry.item_id))
    ?? entries.find(entry => entry.entry_type === "platform") ?? entries[0];
}

function Conversation({ preset, offline }: { preset: DemoPresetInfo; offline: boolean }) {
  const { state, turn, send, wakeFromNotification } = useWorkbench();
  const [entry, setEntry] = useState<EntryContext | undefined>(() => initialEntry(preset));
  const log = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const busy = state.currentReply !== null;
  useLayoutEffect(() => {
    const node = log.current;
    if (node && pinned.current) node.scrollTop = node.scrollHeight;
  }, [state.messages, turn.stack]);

  const shortages = new Map<string, OutOfStockItem>();
  for (const { domain, stage, result } of turn.tools) {
    if (domain !== "sales" || stage !== "execute" || !["prepare_checkout_draft", "calculate_final_price"].includes(result.tool_name)) continue;
    const rows = result.facts?.out_of_stock_items;
    if (!Array.isArray(rows)) continue;
    for (const row of rows) {
      const item = OutOfStockItem.safeParse(row);
      if (item.success) shortages.set(item.data.sku_id, item.data);
    }
  }

  return <div className="buyer-conversation">
    {entry && <EntrySwitcher entries={preset.available_entries} value={entry} onChange={setEntry} />}
    {(state.ownership === "PENDING_HANDOFF" || state.ownership === "HUMAN_OWNED") &&
      <p role="status" className="ownership-notice">{state.ownership === "PENDING_HANDOFF" ? "等待人工接管" : "人工客服已接管"} · AI 已锁定</p>}
    <div className="buyer-history" ref={log} onScroll={e => {
      const node = e.currentTarget;
      pinned.current = node.scrollHeight - node.scrollTop - node.clientHeight < 32;
    }}>
      <Card title={preset.title}><p>{preset.goal_summary}</p></Card>
      <NotificationBanner notifications={state.notifications} user={preset.buyer_user_id} busy={busy} onWake={wakeFromNotification} />
      <BuyerMessageStream messages={state.messages} choice={turn.stack?.disambiguation}
        busy={busy} onChoose={order => void send(order, { entry_context: entry })} />
      <StockNotice items={[...shortages.values()]} />
    </div>
    <BuyerComposer prompts={preset.suggested_prompts} offline={offline} disabled={busy || state.ownership === "RESOLVED"}
      onSend={(text, images) => {
        pinned.current = true;
        void send(text, { entry_context: entry, attachments: images });
      }} />
  </div>;
}

export function BuyerPane() {
  const { state: { session }, syncLiveState } = useWorkbench();
  return <section className="panel buyer-pane" aria-labelledby="buyer-title">
    <div className="pane-head"><span className="pane-marker" aria-hidden="true" /><h2 id="buyer-title">买家视图</h2>
      {session && <button className="refresh-buyer" onClick={() => void syncLiveState()}>刷新消息与进度</button>}</div>
    {session ? <Conversation key={session.session_id} preset={session.preset} offline={session.offline_script_active} />
      : <div className="pane-body"><EmptyState title="选择剧本开始会话">从上方选择一个演练剧本，载入对应的买家与订单。</EmptyState></div>}
  </section>;
}
