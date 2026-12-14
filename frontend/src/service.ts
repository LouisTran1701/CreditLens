import { useCallback, useRef, useState } from "react";

type Availability = "idle" | "starting" | "ready" | "unavailable";

// Render may return an HTML loading page before the FastAPI worker is ready.
export async function waitForModel(signal: AbortSignal, timeout = 90_000) {
  const deadline = Date.now() + timeout;
  let delay = 1000;
  while (!signal.aborted && Date.now() < deadline) {
    try {
      const response = await fetch("/api/health", {
        cache: "no-store",
        signal: AbortSignal.any([
          signal,
          AbortSignal.timeout(Math.min(12000, deadline - Date.now())),
        ]),
      });
      if (response.ok && (await response.json()).ready === true) return true;
    } catch {
      // Retry only readiness checks. Prediction requests require an explicit retry.
    }
    if (signal.aborted) break;
    await new Promise((resolve) => setTimeout(resolve, Math.min(delay, deadline - Date.now())));
    delay = Math.min(8000, delay * 2);
  }
  return false;
}

export function useService() {
  const [state, setState] = useState<Availability>("idle");
  const readyAt = useRef(0);
  const pending = useRef<{ controller: AbortController; result: Promise<boolean> } | null>(null);
  const warm = useCallback(() => {
    if (pending.current) return pending.current.result;
    if (Date.now() - readyAt.current < 5 * 60_000) return Promise.resolve(true);
    const controller = new AbortController();
    setState("starting");
    const result = waitForModel(controller.signal).then((ready) => {
      if (controller.signal.aborted) return false;
      pending.current = null;
      readyAt.current = ready ? Date.now() : 0;
      setState(ready ? "ready" : "unavailable");
      return ready;
    });
    pending.current = { controller, result };
    return result;
  }, []);
  const pause = useCallback(() => {
    pending.current?.controller.abort();
    pending.current = null;
    setState("idle");
  }, []);
  return { state, warm, pause };
}
