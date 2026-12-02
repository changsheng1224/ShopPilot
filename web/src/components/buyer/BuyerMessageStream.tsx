import type { Message } from "../../state/workbenchStore";
import { formatCents, type DisambiguationCard, type OrderStatus } from "../../types/workbench";
import { CheckoutDraftCard } from "./CheckoutDraftCard";

const roles = {
  buyer: ["买", "买家"], ai_agent: ["AI", "AI 客服"], human_agent: ["客", "人工坐席"],
  system: ["系", "系统"], error: ["!", "请求失败"],
} as const;
const statuses: Record<OrderStatus, string> = {
  CREATED: "已创建", PAID: "已付款", SHIPPED: "已发货", DELIVERED: "已签收", COMPLETED: "已完成", CANCELLED: "已取消",
};

export function BuyerMessageStream({ messages, choice, busy, onChoose }: {
  messages: Message[]; choice?: DisambiguationCard | null;
  busy: boolean; onChoose: (order: string) => void;
}) {
  return <>
    <ol className="buyer-messages" aria-label="会话记录" aria-live="polite" aria-relevant="additions">
      {messages.map(m => <li key={m.id} className={"bubble-row role-" + m.role}>
        <span className="avatar" aria-hidden="true">{roles[m.role][0]}</span>
        <div className="bubble-content"><strong className="role-label">{roles[m.role][1]}</strong>
          {m.text && <p className="bubble">{m.text}</p>}
          {m.attachments?.map(img => <img key={img.attachment_id} className="sent-image" alt="买家上传的图片"
            src={`data:${img.mime_type};base64,${img.data_base64}`} />)}
          {m.drafts?.map(draft => <CheckoutDraftCard key={draft.draft_id} draft={draft} />)}
        </div>
      </li>)}
    </ol>
    {choice && <section className="choice-card" aria-label="订单消歧"><h3>{choice.prompt}</h3>
      {choice.options.map(option => <button key={option.option_id} disabled={busy} onClick={() => onChoose(option.order_id)}>
        <strong>{option.product_name}</strong><span>{option.specs_summary} · {statuses[option.order_status]}</span>
        <code>{option.order_id}</code><b>实付 {formatCents(option.paid_cents)}</b>
      </button>)}
    </section>}
  </>;
}
