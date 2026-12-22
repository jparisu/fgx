// Runs apps/experiments/js/app.js on index.html with a minimal DOM and a mock worker.
// The mock worker runs the real worker handler with a fake Pyodide, so the
// page, the client, the worker logic and the pure helpers work together.
// The steps share one page and run in order.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";

import { createWorkerHandler } from "../js/worker.js";
import { createDocument, fire, optionClass } from "./dom.mjs";
import { bikeProfile, options, runResult, uploadProfile } from "./fixtures.mjs";

const CSV_TEXT = "size,color,label\n1.5,red,1\n2.0,blue,0\n";

function csvFile(name, lastModified, bytes) {
  return { name, size: bytes.length, lastModified, arrayBuffer: async () => bytes.buffer };
}

function penguinsProfile() {
  return {
    name: "penguins",
    task: "classification",
    target: "species",
    n_rows: 333,
    n_columns: 3,
    credit: "Horst, Hill and Gorman (2020). CC0 1.0.",
    columns: [
      {
        name: "species",
        kind: "categorical",
        n_unique: 3,
        n_missing: 0,
        examples: ["Gentoo", "Adelie", "Chinstrap"],
        suggested_type: "categorical",
        period: null,
        class_labels: ["Adelie", "Chinstrap", "Gentoo"],
      },
      {
        name: "island",
        kind: "categorical",
        n_unique: 3,
        n_missing: 0,
        examples: ["Biscoe", "Dream", "Torgersen"],
        suggested_type: "categorical",
        period: null,
        class_labels: ["Biscoe", "Dream", "Torgersen"],
      },
      {
        name: "bill_length_mm",
        kind: "numerical",
        n_unique: 163,
        n_missing: 0,
        examples: ["39.1", "39.5", "40.3"],
        suggested_type: "numerical",
        period: null,
        class_labels: null,
      },
    ],
  };
}

// ------------------------------------------------------------ fake Python

const python = { calls: [], runAnswer: "ok", runOverrides: {} };
const ok = (result) => JSON.stringify({ ok: true, result });

const jsonApi = {
  options_json: () => ok(options()),
  profile_dataset_json: (name) => {
    python.calls.push(["profile_dataset_json", name]);
    return ok(name === "penguins" ? penguinsProfile() : bikeProfile());
  },
  profile_csv_json: (text, filename) => {
    python.calls.push(["profile_csv_json", text, filename]);
    return ok({ ...uploadProfile(), name: filename });
  },
  run_json: (configurationText, csvText) => {
    const configuration = JSON.parse(configurationText);
    python.calls.push(["run_json", configuration, csvText]);
    if (python.runAnswer === "error") {
      return JSON.stringify({ ok: false, error: { type: "ValueError", message: "grid_size must be at least 2" } });
    }
    return ok(runResult({ target: configuration.target ?? "cnt", ...python.runOverrides }));
  },
};

// Python callables take keyword arguments through PyProxy.callKwargs.
const install = Object.assign(async () => {}, { callKwargs: async () => {} });

const fakePyodide = {
  loadPackage: async () => {},
  runPython: () => {},
  pyimport: (name) => (name === "micropip" ? { install, destroy: () => {} } : jsonApi),
};

class MockWorker {
  static instances = [];
  static holdRuns = false;
  static heldRuns = [];

  static releaseRuns() {
    for (const run of MockWorker.heldRuns.splice(0)) run();
  }

  constructor(url, workerOptions) {
    this.url = String(url);
    this.workerOptions = workerOptions;
    this.listeners = { message: [], error: [], messageerror: [] };
    this.terminated = false;
    this.received = [];
    this.handle = createWorkerHandler({
      loadPyodide: async () => fakePyodide,
      fetchJson: async () => ({ wheel: "fgx-1.0.0-py3-none-any.whl" }),
      wheelsUrl: "http://localhost:8000/wheels/",
      post: (message) => {
        setTimeout(() => {
          if (this.terminated) return;
          for (const listener of this.listeners.message) listener({ data: structuredClone(message) });
        }, 0);
      },
    });
    MockWorker.instances.push(this);
  }

  addEventListener(type, listener) {
    this.listeners[type].push(listener);
  }

  postMessage(message) {
    const copy = structuredClone(message);
    this.received.push(copy);
    if (copy.type === "run" && MockWorker.holdRuns) {
      MockWorker.heldRuns.push(() => {
        if (!this.terminated) void this.handle(copy);
      });
      return;
    }
    setTimeout(() => {
      if (!this.terminated) void this.handle(copy);
    }, 0);
  }

  terminate() {
    this.terminated = true;
  }
}

// ------------------------------------------------------------------- page

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
const document = createDocument(html);
const windowListeners = {};
const clipboard = [];

globalThis.document = document;
globalThis.Option = optionClass(document);
globalThis.Worker = MockWorker;
globalThis.window = {
  addEventListener: (type, listener) => {
    windowListeners[type] = listener;
  },
  getSelection: () => ({ removeAllRanges() {}, addRange() {} }),
};
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { clipboard: { writeText: async (text) => clipboard.push(text) } },
});

const byId = (id) => document.getElementById(id);
const text = (id) => byId(id).textContent;
const runCalls = () => python.calls.filter((call) => call[0] === "run_json");
const lastRun = () => runCalls().at(-1);

async function settle() {
  for (let index = 0; index < 40; index += 1) await new Promise((resolve) => setTimeout(resolve, 0));
}

function choose(id, value) {
  byId(id).value = value;
  fire(byId(id), "change");
}

function tick(id, checked = true) {
  byId(id).checked = checked;
  fire(byId(id), "change");
}

await import("../js/app.js");
await settle();

describe("web app", () => {
  it("loads the options and the default dataset", () => {
    assert.equal(byId("settings").disabled, false);
    assert.equal(MockWorker.instances.length, 1);
    assert.match(MockWorker.instances[0].url, /\/js\/worker\.js$/);
    assert.deepEqual(MockWorker.instances[0].workerOptions, { type: "module" });
    assert.deepEqual(MockWorker.instances[0].received.map((message) => message.type), [
      "init",
      "options",
      "profileDataset",
    ]);
    assert.deepEqual(byId("dataset").options.map((option) => option.value), ["bike_sharing", "penguins"]);
    assert.equal(text("fgx-version"), "fgx 1.0.0");
    assert.equal(byId("credits-block").hidden, false);
    assert.match(text("dataset-credit"), /^Credit: Fanaee-T/);
    assert.equal(text("data-summary"), "728 rows, 5 columns.");
    assert.equal(byId("target").value, "cnt");
    assert.equal(byId("columns-body").children.length, 5);
    assert.equal(byId("column-4-explain").disabled, true);
    assert.equal(byId("column-1-type").value, "cyclic");
    assert.equal(byId("column-1-period").value, "12");
    assert.equal(byId("column-2-period").disabled, true);
    assert.deepEqual(
      byId("technique-list").querySelectorAll("input:checked").map((input) => input.value),
      ["pdp", "l_pdp"],
    );
    assert.equal(byId("parameter-0").value, "100");
    assert.equal(byId("class-field").hidden, true);
    assert.equal(byId("grid-size").value, "50");
    assert.equal(byId("run-button").disabled, false);
    assert.match(text("status"), /^Ready\./);
    assert.equal(byId("error").hidden, true);
  });

  it("runs with the chosen columns and shows the result", async () => {
    tick("column-2-explain");
    assert.equal(text("columns-hint"), "1 column to explain. Each one adds a column to the figure.");
    fire(byId("config-form"), "submit");
    assert.equal(byId("stop-button").hidden, false);
    await settle();

    const [, configuration, csvText] = lastRun();
    assert.equal(csvText, undefined);
    assert.equal(configuration.dataset, "bike_sharing");
    assert.equal(configuration.target, "cnt");
    assert.deepEqual(configuration.features, ["temp"]);
    assert.deepEqual(configuration.categorical_features, ["season"]);
    assert.deepEqual(configuration.cyclic_features, { mnth: 12 });
    assert.equal(configuration.techniques, null);
    assert.deepEqual(configuration.model_parameters, {});

    assert.equal(byId("result").hidden, false);
    assert.match(byId("figure").src, /^blob:/);
    assert.equal(byId("download").download, "fgx-bike-sharing-cnt-random-forest.png");
    assert.equal(byId("download").href, byId("figure").src);
    assert.ok(byId("summary").children.some((element) => element.textContent === "R² = 0.873"));
    assert.equal(text("python-code"), "import fgx\n");
    assert.equal(text("status"), "Done in 4.2 s.");
    assert.equal(byId("run-button").disabled, false);
    assert.equal(byId("stop-button").hidden, true);

    fire(byId("copy-code"), "click");
    await settle();
    assert.deepEqual(clipboard, ["import fgx\n"]);
    assert.equal(text("copy-status"), "Copied.");
  });

  it("points at invalid settings without running", () => {
    const before = runCalls().length;
    byId("grid-size").value = "1";
    byId("parameter-0").value = "many";
    fire(byId("config-form"), "submit");
    assert.equal(runCalls().length, before);
    assert.equal(byId("form-errors").hidden, false);
    const messages = byId("form-error-list").children.map((item) => item.textContent);
    assert.deepEqual(messages.sort(), ["Grid size must be between 2 and 500.", "n_estimators must be a number."]);
    assert.equal(byId("grid-size").getAttribute("aria-invalid"), "true");
    const button = byId("form-error-list").querySelector("button");
    fire(button, "click");
    assert.ok([byId("grid-size"), byId("parameter-0")].includes(document.activeElement));

    byId("grid-size").value = "50";
    fire(byId("reset-parameters"), "click");
    assert.equal(byId("parameter-0").value, "100");
  });

  it("switches to a classification dataset", async () => {
    choose("dataset", "penguins");
    await settle();
    assert.equal(byId("target").value, "species");
    assert.equal(text("task-hint"), "Auto: classification, judged from the target column.");
    assert.equal(byId("class-field").hidden, false);
    assert.deepEqual(byId("class-name").options.map((option) => option.value), ["", "Adelie", "Chinstrap", "Gentoo"]);
    assert.equal(byId("class-name").options[0].textContent, "Default class (Adelie)");
    assert.deepEqual(byId("technique-list").querySelectorAll("input").map((input) => input.value), [
      "pdp",
      "l_pdp",
      "m_pdp",
    ]);
    assert.equal(byId("class-name").disabled, true);
    assert.match(text("class-hint"), /tick one to choose it\. Stacked techniques always draw every class\.$/);

    tick("technique-2");
    assert.equal(byId("class-name").disabled, false);
    assert.equal(
      text("class-hint"),
      "Only the techniques of one class draw it. Stacked techniques always draw every class.",
    );
    choose("class-name", "Gentoo");
    fire(byId("config-form"), "submit");
    await settle();
    const [, configuration] = lastRun();
    assert.equal(configuration.dataset, "penguins");
    assert.equal(configuration.class_name, "Gentoo");
    assert.deepEqual(configuration.techniques, ["pdp", "l_pdp", "m_pdp"]);
    assert.equal(byId("error").hidden, true);

    tick("technique-2", false);
    assert.equal(byId("class-name").disabled, true);
    fire(byId("config-form"), "submit");
    await settle();
    assert.equal(lastRun()[1].class_name, null);
  });

  it("keeps the classes of a run with the data it ran on", async () => {
    python.runOverrides = { problem_type: "classification", class_names: ["Adelie", "Gentoo"] };
    MockWorker.holdRuns = true;
    fire(byId("config-form"), "submit");
    await settle();
    choose("dataset", "bike_sharing");
    await settle();
    MockWorker.holdRuns = false;
    MockWorker.releaseRuns();
    await settle();
    python.runOverrides = {};
    assert.equal(lastRun()[1].dataset, "penguins");
    assert.equal(byId("class-field").hidden, true);

    choose("dataset", "penguins");
    await settle();
    assert.deepEqual(byId("class-name").options.map((option) => option.value), ["", "Adelie", "Gentoo"]);
  });

  it("rejects a file that is not a CSV before reading it", async () => {
    tick("source-upload");
    assert.equal(byId("upload-block").hidden, false);
    assert.equal(byId("bundled-block").hidden, true);
    assert.equal(text("data-summary"), "Choose a CSV file.");
    assert.equal(byId("run-button").disabled, true);

    byId("csv-file").files = [csvFile("data.xlsx", 1, new Uint8Array(10))];
    fire(byId("csv-file"), "change");
    await settle();
    assert.deepEqual(byId("form-error-list").children.map((item) => item.textContent), [
      "Choose a CSV file (.csv or .txt).",
    ]);
    assert.equal(python.calls.some((call) => call[0] === "profile_csv_json"), false);
  });

  it("reads an uploaded CSV and asks for the target", async () => {
    byId("csv-file").files = [csvFile("shapes.csv", 2, new TextEncoder().encode(CSV_TEXT))];
    fire(byId("csv-file"), "change");
    await settle();
    assert.deepEqual(python.calls.at(-1), ["profile_csv_json", CSV_TEXT, "shapes.csv"]);
    assert.equal(text("data-summary"), "shapes.csv: 6 rows, 3 columns.");
    assert.equal(byId("target").value, "");
    assert.equal(byId("column-1-type").options.length, 1);

    const before = runCalls().length;
    fire(byId("config-form"), "submit");
    assert.equal(runCalls().length, before);
    assert.deepEqual(byId("form-error-list").children.map((item) => item.textContent), ["Choose the target column."]);

    choose("target", "label");
    assert.equal(text("task-hint"), "Auto: classification, judged from the target column.");
    assert.equal(byId("column-2-drop").disabled, true);
    fire(byId("config-form"), "submit");
    await settle();
    const [, configuration, csvText] = lastRun();
    assert.equal(configuration.dataset, null);
    assert.equal(configuration.target, "label");
    assert.deepEqual(configuration.categorical_features, ["color"]);
    assert.equal(csvText, CSV_TEXT);
    assert.match(byId("download").download, /^fgx-shapes-label-random-forest\.png$/);
  });

  it("rejects a file that is not UTF-8 before reading it as a table", async () => {
    const before = python.calls.filter((call) => call[0] === "profile_csv_json").length;
    const latin1 = new Uint8Array([...Buffer.from("ciudad,año,y\nMálaga,1,2\n", "latin1")]);
    byId("csv-file").files = [csvFile("datos.csv", 3, latin1)];
    fire(byId("csv-file"), "change");
    await settle();
    assert.deepEqual(byId("form-error-list").children.map((item) => item.textContent), [
      "datos.csv is not UTF-8 text; save it as CSV with UTF-8",
    ]);
    assert.equal(python.calls.filter((call) => call[0] === "profile_csv_json").length, before);
    assert.equal(byId("run-button").disabled, true);
    assert.equal(byId("error").hidden, true);
  });

  it("shows Python errors readably", async () => {
    tick("source-bundled");
    await settle();
    assert.equal(byId("target").value, "species");
    python.runAnswer = "error";
    fire(byId("config-form"), "submit");
    await settle();
    python.runAnswer = "ok";
    assert.equal(byId("error").hidden, false);
    assert.equal(text("error-message"), "grid_size must be at least 2");
    assert.equal(text("error-type"), "ValueError");
    assert.equal(text("status"), "The run failed.");
    assert.equal(byId("run-button").disabled, false);
  });

  it("stops a long run and restarts Python", async () => {
    MockWorker.holdRuns = true;
    fire(byId("config-form"), "submit");
    await settle();
    assert.equal(byId("stop-button").hidden, false);
    assert.equal(byId("run-button").disabled, true);
    assert.equal(text("status"), "Waiting for Python.");
    assert.match(text("elapsed"), /^\d+ s$/);

    fire(byId("stop-button"), "click");
    MockWorker.holdRuns = false;
    await settle();
    assert.equal(MockWorker.instances.length, 2);
    assert.equal(MockWorker.instances[0].terminated, true);
    assert.equal(MockWorker.instances[1].received[0].type, "init");
    assert.equal(byId("stop-button").hidden, true);
    assert.equal(byId("run-button").disabled, false);
    assert.equal(byId("error").hidden, true);
    assert.equal(text("elapsed"), "");
    assert.match(text("status"), /^Ready\./);

    fire(byId("config-form"), "submit");
    await settle();
    assert.equal(text("status"), "Done in 4.2 s.");
  });

  it("never reported a page error", () => {
    assert.ok(typeof windowListeners.error === "function");
    assert.ok(typeof windowListeners.unhandledrejection === "function");
    assert.notEqual(text("error-title"), "Something went wrong in the page.");
  });
});
