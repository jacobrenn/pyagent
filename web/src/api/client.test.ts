import { afterEach, describe, expect, it, vi } from "vitest";
import { api, onUnauthorized, setServerApiKey } from "./client";

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 401 ? "Unauthorized" : "OK",
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

function sseResponse(body: string): Response {
  const bytes = new TextEncoder().encode(body);
  return {
    ok: true,
    status: 200,
    body: new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(bytes);
        controller.close();
      },
    }),
  } as Response;
}

function requestHeaders(call: unknown[]): Headers {
  const init = call[1] as RequestInit;
  return new Headers(init.headers);
}

afterEach(() => {
  setServerApiKey(null);
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("server API key handling", () => {
  it("adds the in-memory bearer key to JSON requests and clears it on demand", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ status: "ok" }));
    vi.stubGlobal("fetch", fetchMock);

    setServerApiKey("secret");
    await api.health();
    expect(requestHeaders(fetchMock.mock.calls[0]).get("Authorization")).toBe("Bearer secret");

    setServerApiKey(null);
    await api.health();
    expect(requestHeaders(fetchMock.mock.calls[1]).get("Authorization")).toBeNull();
  });

  it("adds the bearer key to both streaming endpoints", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(sseResponse('data: {"type":"done"}\n\n'))
      .mockResolvedValueOnce(sseResponse('data: {"type":"done"}\n\n'));
    vi.stubGlobal("fetch", fetchMock);
    setServerApiKey("stream-secret");

    await api.streamRun({ message: "hello" }, () => {});
    await api.streamAgentRun("reviewer", { message: "hello" }, () => {});

    expect(fetchMock).toHaveBeenCalledTimes(2);
    for (const call of fetchMock.mock.calls) {
      expect(requestHeaders(call).get("Authorization")).toBe("Bearer stream-secret");
    }
  });

  it("notifies listeners when a request is unauthorized", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      jsonResponse({ detail: "Missing or invalid API key." }, 401),
    ));
    const listener = vi.fn();
    const unsubscribe = onUnauthorized(listener);

    await expect(api.health()).rejects.toMatchObject({ status: 401 });
    expect(listener).toHaveBeenCalledTimes(1);

    unsubscribe();
  });

  it("keeps the server key out of browser storage", async () => {
    const values = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => values.set(key, value),
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      jsonResponse({ status: "ok" }),
    ));

    setServerApiKey("memory-only-secret");
    await api.health();

    expect(values.size).toBe(0);
  });
});