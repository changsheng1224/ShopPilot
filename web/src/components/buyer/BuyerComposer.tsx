import { useEffect, useRef, useState, type FormEvent } from "react";
import type { WorkbenchAttachment } from "../../types/workbench";

type Mime = WorkbenchAttachment["mime_type"];
type ImageKind = "damaged_product" | "logistics_label" | "order_screenshot";
type Pending = { name: string; image: WorkbenchAttachment };
const kinds: Record<ImageKind, string> = {
  damaged_product: "商品破损", logistics_label: "物流面单", order_screenshot: "订单截图",
};
const formats = ["image/jpeg", "image/png", "image/webp"] as const;

function readImage(file: File, mime: Mime): Promise<Pending> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("图片读取失败，请重新选择。"));
    reader.onload = () => {
      const data = String(reader.result);
      resolve({ name: file.name, image: {
        attachment_id: crypto.randomUUID(), mime_type: mime, data_base64: data.slice(data.indexOf(",") + 1),
      } });
    };
    reader.readAsDataURL(file);
  });
}

export function BuyerComposer({ prompts, offline, disabled, onSend }: {
  prompts: string[]; offline: boolean; disabled: boolean;
  onSend: (message: string, images: WorkbenchAttachment[]) => void;
}) {
  const [text, setText] = useState("");
  const [pending, setPending] = useState<Pending[]>([]);
  const [reading, setReading] = useState(false);
  const [error, setError] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const live = useRef(true);
  useEffect(() => { live.current = true; return () => { live.current = false; }; }, []);

  async function addFile(file: File | undefined) {
    if (!file) return;
    const mime = formats.find(format => format === file.type);
    if (!mime) { setError("请选择 JPEG、PNG 或 WebP 图片。"); return; }
    if (file.size === 0 || file.size > 5 * 1024 * 1024) { setError("图片不能为空，每张最多 5 MB。"); return; }
    setError(""); setReading(true);
    try {
      const item = await readImage(file, mime);
      if (live.current) setPending(items => [...items, item]);
    } catch (cause) {
      if (live.current) setError(cause instanceof Error ? cause.message : "读取图片失败。");
    } finally {
      if (live.current) setReading(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (disabled || reading || (!text.trim() && !pending.length)) return;
    onSend(text.trim() || "请查看我上传的图片。", pending.map(item => item.image));
    setText(""); setPending([]); setError("");
  }

  return <form className="buyer-composer" onSubmit={submit} aria-label="发送买家消息">
    {prompts.length > 0 && <details className="prompt-picker"><summary>剧本建议用语</summary>
      <div>{prompts.map(prompt => <button type="button" key={prompt} onClick={e => {
        setText(prompt); e.currentTarget.closest("details")?.removeAttribute("open"); input.current?.focus();
      }}>{prompt}</button>)}</div>
    </details>}
    {pending.length > 0 && <ul className="pending-files">{pending.map(({ name, image }) =>
      <li key={image.attachment_id}><img alt="" src={`data:${image.mime_type};base64,${image.data_base64}`} />
        <span>{name}</span>
        <select aria-label={name + " 的图片类型"} value={image.kind_hint ?? ""}
          onChange={e => {
            const kind = e.target.value;
            setPending(items => items.map(item => item.image.attachment_id === image.attachment_id
              ? { ...item, image: { ...item.image, kind_hint: (Object.keys(kinds) as ImageKind[]).find(key => key === kind) } }
              : item));
          }}>
          <option value="">自动识别</option>
          {(Object.keys(kinds) as ImageKind[]).filter(key => offline || key !== "order_screenshot")
            .map(key => <option key={key} value={key}>{kinds[key]}</option>)}
        </select>
        <button type="button" aria-label={"移除 " + name}
          onClick={() => setPending(items => items.filter(item => item.image.attachment_id !== image.attachment_id))}>移除</button>
      </li>)}</ul>}
    <textarea ref={input} aria-label="消息" rows={2} value={text} placeholder="输入买家消息…"
      onChange={e => setText(e.target.value)} onKeyDown={e => {
        if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !e.nativeEvent.isComposing) e.currentTarget.form?.requestSubmit();
      }} />
    {error && <p className="field-error" role="alert">{error}</p>}
    <div className="composer-actions">
      <input ref={picker} type="file" hidden aria-label="上传图片" accept={formats.join(",")} disabled={reading}
        onChange={e => { const file = e.target.files?.[0]; e.target.value = ""; void addFile(file); }} />
      <button className="attach-button" type="button" disabled={reading} onClick={() => picker.current?.click()}>
        {reading ? "读取中…" : "添加图片"}</button>
      <button className="buyer-primary" type="submit" disabled={disabled || reading || (!text.trim() && !pending.length)}>发送</button>
    </div>
  </form>;
}
