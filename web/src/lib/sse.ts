import { ApiErrorResponse, WorkbenchEvent, type StreamRequest } from "../types/workbench";

export class ApiError extends Error {
  constructor(readonly status: number, readonly payload?: ApiErrorResponse) {
    super(payload?.message ?? `请求失败（HTTP ${status}）`);
  }
}

export async function checkResponse(response: Response): Promise<void> {
  if (response.ok) return;
  const body: unknown = await response.json().catch(() => null);
  const error = ApiErrorResponse.safeParse(body);
  throw new ApiError(response.status, error.success ? error.data : undefined);
}

/** A line ending can itself be split between two network reads. */
export async function* readEvents(response: Response, signal?: AbortSignal): AsyncGenerator<WorkbenchEvent> {
  await checkResponse(response);
  if (!response.body || response.headers.get("content-type")?.split(";")[0]?.trim() !== "text/event-stream") {
    throw new Error("服务未返回事件流。");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const cancel = () => { void reader.cancel().catch(() => undefined); };
  signal?.addEventListener("abort", cancel, { once: true });
  let buffer = "";
  let event = "";
  let lines: string[] = [];
  try {
    while (true) {
      signal?.throwIfAborted();
      const { done, value } = await reader.read();
      signal?.throwIfAborted();
      buffer += decoder.decode(value, { stream: !done });
      let end: number;
      while ((end = buffer.search(/[\r\n]/)) !== -1) {
        if (!done && end === buffer.length - 1 && buffer[end] === "\r") break;
        const line = buffer.slice(0, end);
        buffer = buffer.slice(end + (buffer.startsWith("\r\n", end) ? 2 : 1));
        if (line === "") {
          if (lines.length) {
            const payload: unknown = JSON.parse(lines.join("\n"));
            const frame = WorkbenchEvent.parse({ event, data: payload });
            yield frame;
            if (frame.event === "done" || frame.event === "error") return;
          }
          event = "";
          lines = [];
        } else {
          const separator = line.indexOf(":");
          const field = separator < 0 ? line : line.slice(0, separator);
          const text = separator < 0 ? "" : line.slice(separator + 1).replace(/^ /, "");
          if (field === "event") event = text;
          if (field === "data") lines.push(text);
        }
      }
      if (done) throw new Error("事件流意外中断，未收到结束事件。");
    }
  } finally {
    signal?.removeEventListener("abort", cancel);
    try { await reader.cancel(); } finally { reader.releaseLock(); }
  }
}

export async function* streamChat(body: StreamRequest, signal?: AbortSignal): AsyncGenerator<WorkbenchEvent> {
  const response = await fetch("/api/chat/stream", {
    method: "POST", signal,
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
  });
  yield* readEvents(response, signal);
}
