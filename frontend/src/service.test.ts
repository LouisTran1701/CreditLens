import { afterEach, expect, it, vi } from "vitest";
import { waitForModel } from "./service";
import { presets, score } from "./model";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("waits past an HTML loading page, a cold minute and an unhealthy response", async () => {
  vi.useFakeTimers();
  const start = Date.now();
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(new Response("<html>Starting</html>"))
    .mockImplementation(async () => Response.json({ ready: Date.now() - start >= 60_000 }));
  vi.stubGlobal("fetch", fetch);
  const ready = waitForModel(new AbortController().signal);
  await vi.advanceTimersByTimeAsync(59_000);
  const before = fetch.mock.calls.length;
  await vi.advanceTimersByTimeAsync(31_000);
  expect(await ready).toBe(true);
  expect(fetch).toHaveBeenCalledTimes(before + 1);
});

it("stops after 90 seconds and retries only health checks", async () => {
  vi.useFakeTimers();
  const fetch = vi.fn(async () => new Response(null, { status: 503 }));
  vi.stubGlobal("fetch", fetch);
  const signal = new AbortController().signal;
  const result = expect(score(presets, signal, () => waitForModel(signal))).rejects.toThrow(
    "unavailable",
  );
  await vi.advanceTimersByTimeAsync(90_000);
  await result;
  const calls = fetch.mock.calls.length;
  await vi.advanceTimersByTimeAsync(90_000);
  expect(fetch).toHaveBeenCalledTimes(calls);
  expect(calls).toBeLessThan(16);
});
