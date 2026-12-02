import { useEffect, useId, useRef, useState } from "react";
import { formatCents, type AppliedDiscountLine, type CheckoutDraft, type OutOfStockItem } from "../../types/workbench";

const layers: Record<AppliedDiscountLine["layer"], string> = {
  full_reduction: "满减", shop: "店铺券", platform: "平台券", vip: "VIP", floor_adjustment: "保底调整",
};

export function StockNotice({ items }: { items: OutOfStockItem[] }) {
  if (!items.length) return null;
  return <aside className="stock-notice" aria-label="缺货与替代规格">
    {items.map(item => <div key={item.sku_id}><strong>{item.sku_id} 库存不足</strong>
      <p>需要 {item.requested_qty} 件，当前可用 {item.available_stock} 件。</p>
      {item.alternatives?.length ? <ul>{item.alternatives.map(sku =>
        <li key={sku.sku_id}>替代规格 {sku.sku_id} · {Object.values(sku.specs ?? {}).join(" / ")} · {formatCents(sku.price_cents)}</li>
      )}</ul> : <p>暂无替代规格。</p>}
    </div>)}
  </aside>;
}

function QuoteDetails({ draft }: { draft: CheckoutDraft }) {
  const { quote } = draft;
  return <>
    <p className="draft-id">配单号 <code>{draft.draft_id}</code></p>
    <ul className="quote-items">{quote.items.map(line => <li key={line.sku_id}>
      <div><strong>{line.product_name}</strong><small>{line.sku_id} · {formatCents(line.unit_price_cents)} × {line.qty}</small></div>
      <b>{formatCents(line.subtotal_cents)}</b>
    </li>)}</ul>
    <dl className="quote-prices">
      <div><dt>原价小计</dt><dd>{formatCents(quote.original_total_cents)}</dd></div>
      {quote.applied_discounts?.map((line, index) => <div key={index}>
        <dt>{layers[line.layer]} · {line.label}</dt>
        <dd>{line.layer === "floor_adjustment" ? "+" : "−"}{formatCents(line.discount_cents)}</dd>
      </div>)}
      <div><dt>合计优惠</dt><dd>{formatCents(quote.discount_total_cents)}</dd></div>
      <div className="payable"><dt>最终实付</dt><dd>{formatCents(quote.final_payable_cents)}</dd></div>
    </dl>
    <StockNotice items={quote.out_of_stock_items ?? []} />
    <p className="quote-notice">{draft.notice}</p>
  </>;
}

function ConfirmDialog({ draft, onCancel, onConfirm }: { draft: CheckoutDraft; onCancel: () => void; onConfirm: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const title = useId();
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  return <dialog className="checkout-dialog" ref={dialog} aria-labelledby={title} onCancel={onCancel}>
    <h3 id={title}>买家自主确认下单</h3>
    <QuoteDetails draft={draft} />
    <p>本次确认为本地模拟，不会创建订单或扣款。</p>
    <div className="dialog-actions"><button autoFocus onClick={onCancel}>取消</button>
      <button className="buyer-primary" onClick={onConfirm}>确认模拟下单</button></div>
  </dialog>;
}

export function CheckoutDraftCard({ draft }: { draft: CheckoutDraft }) {
  const [step, setStep] = useState<"ready" | "confirm" | "received">("ready");
  return <section className="checkout-card" aria-label="导购配单">
    <div className="quote-heading"><h3>导购配单</h3><span>买家自主结算</span></div>
    <QuoteDetails draft={draft} />
    {step === "received" ? <p className="receipt" role="status">买家已自行确认模拟下单（未通过 Agent 写库/扣款）</p>
      : <><p className="quote-boundary">仅配单辅助，需买家自行确认支付。</p>
        <button className="buyer-primary" disabled={!draft.quote.in_stock} onClick={() => setStep("confirm")}>买家确认下单支付</button></>}
    {step === "confirm" && <ConfirmDialog draft={draft} onCancel={() => setStep("ready")} onConfirm={() => setStep("received")} />}
  </section>;
}
