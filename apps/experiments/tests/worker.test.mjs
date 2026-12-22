import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { FgxError } from "../js/state.mjs";

import {
  API_MODULE,
  PYODIDE_INDEX_URL,
  PYODIDE_PACKAGES,
  PYODIDE_VERSION,
  REFRESH_IMPORTS_PYTHON,
  SETUP_PYTHON,
  SITE_PACKAGES_PYTHON,
  createWorkerHandler,
} from "../js/worker.js";

const WHEELS_URL = "https://example.test/fgx/wheels/";
const WHEEL = "fgx-1.0.0-py3-none-any.whl";
const WHEEL_BYTES = new Uint8Array([80, 75, 3, 4]);
const SITE_PACKAGES = "/lib/python3.12/site-packages";

const ok = (result) => JSON.stringify({ ok: true, result });

/**
 * Fake Pyodide whose fgx._applying.json_api module records its calls.
 * `answers` maps a json_api function name to a function returning its text.
 */
function fakePyodide(answers = {}) {
  const log = [];
  const api = {};
  for (const name of ["options_json", "profile_dataset_json", "profile_csv_json", "run_json"]) {
    api[name] = (...args) => {
      log.push([name, ...args]);
      return (answers[name] ?? (() => ok({ called: name })))(...args);
    };
  }
  const pyodide = {
    loadPackage: async (names) => log.push(["loadPackage", names]),
    runPython: (code) => {
      log.push(["runPython", code]);
      return code === SITE_PACKAGES_PYTHON ? SITE_PACKAGES : undefined;
    },
    unpackArchive: (buffer, format, options) => log.push(["unpackArchive", buffer, format, options]),
    pyimport: (name) => {
      log.push(["pyimport", name]);
      if (name === API_MODULE) return api;
      throw new Error(`No module named '${name}'`);
    },
  };
  return { pyodide, log };
}

/** Handler wired to a fake Pyodide; `posted` collects every reply. */
function setup({ answers, manifest = { wheel: WHEEL }, loadPyodide, fetchBytes } = {}) {
  const { pyodide, log } = fakePyodide(answers);
  const posted = [];
  const loads = [];
  const handle = createWorkerHandler({
    loadPyodide:
      loadPyodide ??
      (async (options) => {
        loads.push(options);
        return pyodide;
      }),
    fetchJson: async (url) => {
      log.push(["fetchJson", url]);
      return typeof manifest === "function" ? manifest() : manifest;
    },
    fetchBytes:
      fetchBytes ??
      (async (url) => {
        log.push(["fetchBytes", url]);
        return WHEEL_BYTES;
      }),
    wheelsUrl: WHEELS_URL,
    post: (message) => posted.push(message),
  });
  const results = () => posted.filter((message) => message.kind === "result");
  return { handle, posted, results, log, loads };
}

describe("worker constants", () => {
  it("pins one Pyodide version in the CDN URL", () => {
    assert.match(PYODIDE_VERSION, /^\d+\.\d+\.\d+$/);
    assert.equal(PYODIDE_INDEX_URL, `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`);
  });

  it("loads the scientific stack and selects the Agg backend", () => {
    assert.deepEqual([...PYODIDE_PACKAGES], ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]);
    assert.match(SETUP_PYTHON, /os\.environ\["MPLBACKEND"\] = "AGG"/);
  });
});

describe("createWorkerHandler", () => {
  it("starts Python, installs the wheel and answers init", async () => {
    const { handle, posted, log, loads } = setup();
    await handle({ id: 1, type: "init" });
    assert.deepEqual(loads, [{ indexURL: PYODIDE_INDEX_URL }]);
    assert.deepEqual(
      log.map((entry) => entry[0]),
      ["loadPackage", "runPython", "fetchJson", "fetchBytes", "runPython", "unpackArchive", "runPython", "pyimport"],
    );
    assert.deepEqual(log[0], ["loadPackage", [...PYODIDE_PACKAGES]]);
    assert.deepEqual(log[1], ["runPython", SETUP_PYTHON]);
    assert.deepEqual(log[2], ["fetchJson", `${WHEELS_URL}manifest.json`]);
    assert.deepEqual(log[3], ["fetchBytes", `${WHEELS_URL}${WHEEL}`]);
    assert.deepEqual(log[7], ["pyimport", API_MODULE]);
    assert.deepEqual(
      posted.map((message) => [message.id, message.kind, message.stage]),
      [
        [1, "progress", "python"],
        [1, "progress", "packages"],
        [1, "progress", "fgx"],
        [1, "result", undefined],
      ],
    );
    assert.deepEqual(posted[3], { id: 1, kind: "result", ok: true, result: { pyodideVersion: PYODIDE_VERSION } });
  });

  it("unpacks the downloaded wheel into site-packages before importing fgx", async () => {
    const { handle, results, log } = setup();
    await handle({ id: 1, type: "init" });
    const unpack = log.findIndex((entry) => entry[0] === "unpackArchive");
    assert.deepEqual(log[unpack], ["unpackArchive", WHEEL_BYTES, "wheel", { extractDir: SITE_PACKAGES }]);
    const refresh = log.findIndex((entry) => entry[0] === "runPython" && entry[1] === REFRESH_IMPORTS_PYTHON);
    const importApi = log.findIndex((entry) => entry[0] === "pyimport" && entry[1] === API_MODULE);
    assert.ok(unpack < refresh && refresh < importApi);
    assert.ok(!log.some((entry) => entry[0] === "pyimport" && entry[1] === "micropip"));
    assert.equal(results()[0].ok, true);
  });

  it("reports a wheel that cannot be downloaded and retries it on the next request", async () => {
    let available = false;
    const { handle, results, log } = setup({
      fetchBytes: async (url) => {
        if (!available) throw new FgxError("SetupError", `Could not load ${url} (HTTP 404).`);
        return WHEEL_BYTES;
      },
    });
    await handle({ id: 1, type: "init" });
    assert.deepEqual(results()[0].error, {
      type: "SetupError",
      message: `Could not load ${WHEELS_URL}${WHEEL} (HTTP 404).`,
    });
    assert.ok(!log.some((entry) => entry[0] === "unpackArchive"));
    available = true;
    await handle({ id: 2, type: "init" });
    assert.equal(results()[1].ok, true);
  });

  it("starts Python once for many requests and parses answers", async () => {
    const options = { version: "1.0.0", datasets: [] };
    const { handle, results, loads } = setup({ answers: { options_json: () => ok(options) } });
    await Promise.all([handle({ id: 1, type: "init" }), handle({ id: 2, type: "options" })]);
    await handle({ id: 3, type: "options" });
    assert.equal(loads.length, 1);
    assert.deepEqual(results().map((message) => [message.id, message.ok]), [[1, true], [2, true], [3, true]]);
    assert.deepEqual(results()[2].result, options);
  });

  it("passes profile and run arguments as strings", async () => {
    const { handle, posted, log } = setup();
    await handle({ id: 1, type: "profileDataset", payload: { name: "penguins" } });
    await handle({ id: 2, type: "profileCsv", payload: { text: "a,b\n1,2\n" } });
    await handle({ id: 3, type: "profileCsv", payload: { text: "a\n1\n", filename: "mine.csv" } });
    await handle({ id: 4, type: "run", payload: { configuration: { dataset: "penguins", grid_size: 20 } } });
    await handle({ id: 5, type: "run", payload: { configuration: { dataset: null }, csvText: "a,b\n1,2\n" } });
    const calls = log.filter((entry) => entry[0].endsWith("_json"));
    assert.deepEqual(calls, [
      ["profile_dataset_json", "penguins"],
      ["profile_csv_json", "a,b\n1,2\n", "data.csv"],
      ["profile_csv_json", "a\n1\n", "mine.csv"],
      ["run_json", '{"dataset":"penguins","grid_size":20}'],
      ["run_json", '{"dataset":null}', "a,b\n1,2\n"],
    ]);
    assert.ok(posted.some((message) => message.id === 4 && message.stage === "run"));
    assert.ok(posted.filter((message) => message.kind === "result").every((message) => message.ok));
  });

  it("checks the payload before starting Python", async () => {
    const { handle, results, log, loads } = setup();
    await handle({ id: 1, type: "profileCsv", payload: { text: "" } });
    await handle({ id: 2, type: "profileDataset", payload: {} });
    await handle({ id: 3, type: "run", payload: { configuration: [] } });
    await handle({ id: 4, type: "run" });
    assert.deepEqual(results().map((message) => message.error.type), [
      "RequestError",
      "RequestError",
      "RequestError",
      "RequestError",
    ]);
    assert.equal(log.filter((entry) => entry[0].endsWith("_json")).length, 0);
    assert.equal(loads.length, 0);
  });

  it("reports errors returned or raised by Python", async () => {
    const traceback = new Error(
      'Traceback (most recent call last):\n  File "<exec>", line 3\nKeyError: \'species\'\n',
    );
    traceback.type = "KeyError";
    const { handle, results } = setup({
      answers: {
        run_json: () => JSON.stringify({ ok: false, error: { type: "ValueError", message: "grid_size must be at least 2" } }),
        profile_dataset_json: () => {
          throw traceback;
        },
        options_json: () => "<html>",
      },
    });
    await handle({ id: 1, type: "run", payload: { configuration: { grid_size: 1 } } });
    await handle({ id: 2, type: "profileDataset", payload: { name: "penguins" } });
    await handle({ id: 3, type: "options" });
    assert.deepEqual(results().map((message) => message.error), [
      { type: "ValueError", message: "grid_size must be at least 2" },
      { type: "KeyError", message: "'species'" },
      { type: "ProtocolError", message: "fgx returned an answer that is not JSON." },
    ]);
  });

  it("reports a failed start and retries it on the next request", async () => {
    let manifest = { wheel: "not-a-wheel" };
    const { handle, results, loads } = setup({ manifest: () => manifest });
    await handle({ id: 1, type: "init" });
    assert.equal(results()[0].ok, false);
    assert.equal(results()[0].error.type, "SetupError");
    manifest = { wheel: WHEEL };
    await handle({ id: 2, type: "options" });
    assert.equal(results()[1].ok, true);
    assert.equal(loads.length, 2);
  });

  it("rejects unknown and malformed requests", async () => {
    const { handle, posted } = setup({
      loadPyodide: async () => {
        throw new Error("must not start Python");
      },
    });
    await handle({ id: 7, type: "explode" });
    await handle(null);
    assert.deepEqual(posted, [
      { id: 7, kind: "result", ok: false, error: { type: "RequestError", message: 'Unknown request "explode".' } },
      { id: null, kind: "result", ok: false, error: { type: "RequestError", message: 'Unknown request "undefined".' } },
    ]);
  });
});
