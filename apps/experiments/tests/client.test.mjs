import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { createWorkerClient } from "../js/client.mjs";
import { FgxError } from "../js/state.mjs";

/** Stand-in for a Web Worker: records posted messages and lets tests reply. */
class MockWorker {
  constructor() {
    this.listeners = { message: [], error: [], messageerror: [] };
    this.posted = [];
    this.terminated = false;
  }

  addEventListener(type, listener) {
    this.listeners[type].push(listener);
  }

  postMessage(message) {
    this.posted.push(message);
  }

  terminate() {
    this.terminated = true;
  }

  reply(data) {
    for (const listener of this.listeners.message) listener({ data });
  }

  fail(message) {
    const event = { message, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    for (const listener of this.listeners.error) listener(event);
    return event;
  }
}

describe("createWorkerClient", () => {
  it("posts a request and resolves with the result", async () => {
    const worker = new MockWorker();
    const client = createWorkerClient(worker);
    const answer = client.request("profileDataset", { name: "penguins" });
    assert.deepEqual(worker.posted, [{ id: 1, type: "profileDataset", payload: { name: "penguins" } }]);
    worker.reply({ id: 1, kind: "result", ok: true, result: { n_rows: 333 } });
    assert.deepEqual(await answer, { n_rows: 333 });
    assert.equal(client.pending(), 0);
  });

  it("routes progress and matches answers to their request", async () => {
    const worker = new MockWorker();
    const client = createWorkerClient(worker);
    const stages = [];
    const first = client.request("init", {}, { onProgress: (message) => stages.push(message.stage) });
    const second = client.request("options");
    assert.deepEqual(worker.posted.map((message) => message.id), [1, 2]);
    assert.deepEqual(worker.posted[1].payload, {});
    worker.reply({ id: 1, kind: "progress", stage: "python", message: "Loading Python." });
    worker.reply({ id: 2, kind: "result", ok: true, result: "options" });
    worker.reply({ id: 1, kind: "progress", stage: "fgx", message: "Installing fgx." });
    worker.reply({ id: 1, kind: "result", ok: true, result: "ready" });
    assert.equal(await second, "options");
    assert.equal(await first, "ready");
    assert.deepEqual(stages, ["python", "fgx"]);
  });

  it("ignores answers to unknown requests and fills missing error details", async () => {
    const worker = new MockWorker();
    const client = createWorkerClient(worker);
    const answer = client.request("run", { configuration: {} });
    worker.reply({ id: 99, kind: "result", ok: true, result: "other" });
    worker.reply(null);
    assert.equal(client.pending(), 1);
    worker.reply({ id: 1, kind: "result", ok: false });
    await assert.rejects(answer, (error) => error.type === "Error" && error.message !== "");
  });

  it("rejects with the reported error", async () => {
    const worker = new MockWorker();
    const client = createWorkerClient(worker);
    const answer = client.request("run", { configuration: {} });
    worker.reply({ id: 1, kind: "result", ok: false, error: { type: "ValueError", message: "bad grid" } });
    await assert.rejects(answer, (error) => error instanceof FgxError && error.type === "ValueError" && error.message === "bad grid");
  });

  it("rejects every pending request when the worker crashes", async () => {
    const worker = new MockWorker();
    const client = createWorkerClient(worker);
    const first = client.request("init");
    const second = client.request("options");
    const event = worker.fail("SyntaxError: import");
    await assert.rejects(first, (error) => error.type === "WorkerError" && error.message.includes("SyntaxError: import"));
    await assert.rejects(second, (error) => error.type === "WorkerError");
    assert.equal(event.defaultPrevented, true);
    assert.equal(worker.terminated, true);
    await assert.rejects(client.request("options"), (error) => error.type === "WorkerStopped");
  });

  it("stops the worker on terminate", async () => {
    const worker = new MockWorker();
    const client = createWorkerClient(worker);
    const answer = client.request("run", { configuration: {} });
    client.terminate("Stopped by the user.");
    client.terminate("Again.");
    await assert.rejects(answer, (error) => error.type === "Stopped" && error.message === "Stopped by the user.");
    assert.equal(worker.terminated, true);
    await assert.rejects(client.request("options"), (error) => error.type === "WorkerStopped");
    assert.equal(worker.posted.length, 1);
  });
});
