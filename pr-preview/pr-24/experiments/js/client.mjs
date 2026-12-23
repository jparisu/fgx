/**
 * Promise-based client of the Python worker (apps/experiments/js/worker.js).
 *
 * Requests are `{id, type, payload}` messages. The worker answers with
 * `{id, kind: "progress", stage, message}` while it works and one
 * `{id, kind: "result", ok, result | error}` at the end.
 */

import { FgxError } from "./state.mjs";

/**
 * Wrap a worker in a request/response client.
 *
 * @param {{postMessage: function, addEventListener: function, terminate: function}} worker
 *   A Web Worker, or any object with the same three methods.
 * @returns {{request: function(string, object=, {onProgress?: function}=): Promise<*>,
 *   terminate: function(string=): void, pending: function(): number}} The client.
 *   `request` resolves with the result and rejects with an {@link FgxError}.
 */
export function createWorkerClient(worker) {
  const waiting = new Map();
  let nextId = 1;
  let closed = false;

  function rejectAll(type, message) {
    for (const entry of waiting.values()) entry.reject(new FgxError(type, message));
    waiting.clear();
  }

  worker.addEventListener("message", (event) => {
    const message = event.data ?? {};
    const entry = waiting.get(message.id);
    if (entry === undefined) return;
    if (message.kind === "progress") {
      entry.onProgress?.(message);
      return;
    }
    waiting.delete(message.id);
    if (message.ok) {
      entry.resolve(message.result);
    } else {
      const error = message.error ?? {};
      entry.reject(new FgxError(error.type || "Error", error.message || "The worker reported an error."));
    }
  });

  worker.addEventListener("error", (event) => {
    event.preventDefault?.();
    closed = true;
    worker.terminate();
    const detail = event.message ? ` (${event.message})` : "";
    rejectAll(
      "WorkerError",
      `The Python worker stopped${detail}. Reload the page, or use a recent Chrome, Edge, Firefox or Safari.`,
    );
  });

  worker.addEventListener("messageerror", () => {
    rejectAll("WorkerError", "The Python worker sent a message that could not be read.");
  });

  return {
    request(type, payload = {}, { onProgress } = {}) {
      if (closed) {
        return Promise.reject(new FgxError("WorkerStopped", "The Python worker is not running."));
      }
      const id = nextId;
      nextId += 1;
      return new Promise((resolve, reject) => {
        waiting.set(id, { resolve, reject, onProgress });
        worker.postMessage({ id, type, payload });
      });
    },
    terminate(reason = "Stopped.") {
      if (closed) return;
      closed = true;
      worker.terminate();
      rejectAll("Stopped", reason);
    },
    pending() {
      return waiting.size;
    },
  };
}
