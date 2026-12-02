import type { TaskNotificationDTO } from "../../types/workbench";

export function NotificationBanner({ notifications, user, busy, onWake }: {
  notifications: TaskNotificationDTO[]; user: string; busy: boolean; onWake: (note: TaskNotificationDTO) => void;
}) {
  const unread = notifications.filter(note => !note.read_at && note.audience === "buyer" && note.user_id === user);
  if (!unread.length) return null;
  return <section className="buyer-notices" aria-label="买家进度通知">
    {unread.map(note => <article key={note.notification_id}><h3>服务进度更新</h3><p>{note.message}</p>
      <button className="buyer-link" disabled={busy} onClick={() => onWake(note)}>基于此进度续办（新会话）</button>
    </article>)}
  </section>;
}
