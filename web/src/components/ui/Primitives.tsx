import { useId, type ReactNode } from "react";

export function Card({ title, children }: { title: string; children: ReactNode }) {
  const titleId = useId();
  return <section className="card" aria-labelledby={titleId}><h3 id={titleId}>{title}</h3>{children}</section>;
}

export function StatusBadge({ children, tone = "neutral" }: {
  children: ReactNode; tone?: "neutral" | "active" | "pending" | "danger";
}) {
  return <span className={`status status-${tone}`}><i aria-hidden="true" />{children}</span>;
}

export function EmptyState({ title, children, variant = "chat" }: {
  title: string; children: ReactNode; variant?: "chat" | "trace" | "desk";
}) {
  return <div className="empty-state">
    <span aria-hidden="true" className={`empty-symbol symbol-${variant}`}><i /><i /><i /></span>
    <h3>{title}</h3><p>{children}</p>
  </div>;
}
