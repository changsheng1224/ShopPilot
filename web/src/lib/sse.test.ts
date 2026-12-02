import { describe, expect, it } from "vitest";
import sample from "../../../tests/fixtures/workbench_contract_samples.json";
import { WorkbenchEvent } from "../types/workbench";
import { ApiError, readEvents } from "./sse";

function response(text: string, stride = 1) {
  const bytes = new TextEncoder().encode(text);
  let cursor = 0;
  return new Response(new ReadableStream<Uint8Array>({
    pull(controller) {
      if (cursor >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(cursor, cursor + stride));
      cursor += stride;
    },
  }), { headers: { "Content-Type": "text/event-stream; charset=utf-8" } });
}
async function collect(res: Response) {
  const frames: WorkbenchEvent[] = [];
  for await (const frame of readEvents(res)) frames.push(frame);
  return frames;
}

describe("SSE wire protocol", () => {
  it.each(["\n", "\r\n"])("decodes real frames, including split Chinese and multiline data (%j)", async eol => {
    const wire = sample.frames.map(frame => [
      ": heartbeat", "event: " + frame.event,
      ...JSON.stringify(frame.data, null, 2).split("\n").map(line => "data: " + line), "", "",
    ].join(eol)).join("");
    expect(await collect(response(wire))).toEqual(sample.frames);
  });

  it("delivers a frame before the next read and releases the body on abort", async () => {
    const controller = new AbortController();
    let cancelled = false;
    const body = new ReadableStream<Uint8Array>({
      start(c) { c.enqueue(new TextEncoder().encode('event: token\ndata: {"text":"处理中"}\n\n')); },
      cancel() { cancelled = true; },
    });
    const events = readEvents(new Response(body, { headers: { "Content-Type": "text/event-stream" } }), controller.signal);
    expect((await events.next()).value).toEqual({ event: "token", data: { text: "处理中" } });
    const waiting = events.next();
    controller.abort();
    await expect(waiting).rejects.toMatchObject({ name: "AbortError" });
    expect(cancelled).toBe(true);
    expect(body.locked).toBe(false);
  });

  it("requires a complete terminal frame and validates event payloads", async () => {
    await expect(collect(response('event: done\ndata: {"session_id":"x","ownership_state":"AI_ACTIVE"}\n')))
      .rejects.toThrow("意外中断");
    await expect(collect(response('event: token\ndata: {"text":24}\n\n'))).rejects.toThrow();
    const error = { event: "error", data: { error_code: "LLM_UNAVAILABLE", message: "服务暂不可用" } };
    expect(await collect(response(`event: error\ndata: ${JSON.stringify(error.data)}\n\n`))).toEqual([error]);
  });

  it("preserves the HTTP status and structured API error", async () => {
    const data = { error_code: "FORBIDDEN_ACCESS", message: "此环境不可演示。", detail: null };
    const stream = collect(new Response(JSON.stringify(data), { status: 403 }));
    await expect(stream).rejects.toBeInstanceOf(ApiError);
    await expect(stream).rejects.toMatchObject({ status: 403, message: data.message, payload: data });
  });
});
