/**
 * Module Web Worker that runs fgx in the browser with Pyodide.
 *
 * Requests are `{id, type, payload}` messages with type "init", "options",
 * "profileDataset" ({name}), "profileCsv" ({text, filename}) or "run"
 * ({configuration, csvText}). Replies are described in apps/experiments/js/client.mjs.
 * The logic lives in createWorkerHandler so tests can run it with a fake Pyodide.
 */

import { FgxError, describeError, parseEnvelope, wheelUrl } from "./state.mjs";

/**
 * Pyodide release loaded from jsDelivr. This is the only place to bump it.
 * The new release must ship NumPy, pandas, SciPy, scikit-learn and Matplotlib.
 * Their versions may be older than the floors in pyproject.toml (0.27.2 ships
 * scikit-learn 1.6.1, fgx asks for 1.10): the wheel is unpacked without
 * dependency resolution, see SITE_PACKAGES_PYTHON.
 */
export const PYODIDE_VERSION = "0.27.2";

export const PYODIDE_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

/** Packages loaded from the Pyodide distribution before fgx is installed. */
export const PYODIDE_PACKAGES = Object.freeze([
  "numpy",
  "pandas",
  "scipy",
  "scikit-learn",
  "matplotlib",
]);

/**
 * Python expression with the folder where the fgx wheel is unpacked.
 *
 * The wheel is unpacked there with pyodide.unpackArchive instead of installed
 * with micropip. micropip resolves dependencies and refuses the scikit-learn
 * that Pyodide ships when it is older than the floor in pyproject.toml, and the
 * micropip of Pyodide 0.27 never downloads the wheel when `deps=False`
 * ("attempted to install wheel before downloading it?"). The app does not use
 * the parts of fgx that need the newer version (categorical_encoding="native")
 * nor tqdm.
 */
export const SITE_PACKAGES_PYTHON = 'import sysconfig\nsysconfig.get_path("purelib")\n';

/** Makes Python see the files unpacked after it started. */
export const REFRESH_IMPORTS_PYTHON = "import importlib\nimportlib.invalidate_caches()\n";

/** Selects the non-interactive Matplotlib backend; workers have no DOM. */
export const SETUP_PYTHON = 'import os\nos.environ["MPLBACKEND"] = "AGG"\n';

/** Python module that answers every request. */
export const API_MODULE = "fgx._applying.json_api";

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function requireText(value, name) {
  if (typeof value !== "string" || value === "") {
    throw new FgxError("RequestError", `The request needs a non-empty "${name}".`);
  }
}

/**
 * Create the message handler of the worker.
 *
 * Python starts on the first request and only once; a failed start is retried
 * by the next request.
 *
 * @param {object} deps Dependencies.
 * @param {function(object): Promise<object>} deps.loadPyodide Pyodide's `loadPyodide`.
 * @param {function(string): Promise<object>} deps.fetchJson Fetches and parses a JSON file.
 * @param {function(string): Promise<Uint8Array>} deps.fetchBytes Fetches a binary file.
 * @param {string} deps.wheelsUrl URL of the folder with manifest.json and the wheel, ending with "/".
 * @param {function(object): void} deps.post Sends a reply to the page.
 * @returns {function(object): Promise<void>} Handles one request message and posts its replies.
 */
export function createWorkerHandler({ loadPyodide, fetchJson, fetchBytes, wheelsUrl, post }) {
  let api = null;

  function progress(id, stage, message) {
    post({ id, kind: "progress", stage, message });
  }

  async function initialize(id) {
    progress(id, "python", "Loading Python in your browser. The first time takes 10-20 s.");
    const pyodide = await loadPyodide({ indexURL: PYODIDE_INDEX_URL });
    progress(id, "packages", "Loading NumPy, pandas, SciPy, scikit-learn and Matplotlib.");
    await pyodide.loadPackage([...PYODIDE_PACKAGES]);
    pyodide.runPython(SETUP_PYTHON);
    progress(id, "fgx", "Installing fgx.");
    const manifest = await fetchJson(new URL("manifest.json", wheelsUrl).href);
    const wheel = await fetchBytes(wheelUrl(manifest, wheelsUrl));
    pyodide.unpackArchive(wheel, "wheel", { extractDir: pyodide.runPython(SITE_PACKAGES_PYTHON) });
    pyodide.runPython(REFRESH_IMPORTS_PYTHON);
    return pyodide.pyimport(API_MODULE);
  }

  function ready(id) {
    if (api === null) {
      api = initialize(id).catch((error) => {
        api = null;
        throw error;
      });
    }
    return api;
  }

  function call(module, name, args) {
    const envelope = parseEnvelope(module[name](...args));
    if (envelope.ok) return envelope.result;
    throw new FgxError(envelope.error.type, envelope.error.message);
  }

  async function dispatch(id, type, payload) {
    switch (type) {
      case "init":
        await ready(id);
        return { pyodideVersion: PYODIDE_VERSION };
      case "options":
        return call(await ready(id), "options_json", []);
      case "profileDataset":
        requireText(payload.name, "name");
        return call(await ready(id), "profile_dataset_json", [payload.name]);
      case "profileCsv": {
        requireText(payload.text, "text");
        const filename =
          typeof payload.filename === "string" && payload.filename !== "" ? payload.filename : "data.csv";
        return call(await ready(id), "profile_csv_json", [payload.text, filename]);
      }
      case "run": {
        if (!isObject(payload.configuration)) {
          throw new FgxError("RequestError", 'The request needs a "configuration" object.');
        }
        const module = await ready(id);
        const args = [JSON.stringify(payload.configuration)];
        if (typeof payload.csvText === "string") args.push(payload.csvText);
        progress(id, "run", "Training the model and computing the explanations.");
        return call(module, "run_json", args);
      }
      default:
        throw new FgxError("RequestError", `Unknown request "${type}".`);
    }
  }

  return async function handleMessage(message) {
    const id = message?.id ?? null;
    try {
      const payload = isObject(message?.payload) ? message.payload : {};
      const result = await dispatch(id, message?.type, payload);
      post({ id, kind: "result", ok: true, result });
    } catch (error) {
      post({ id, kind: "result", ok: false, error: describeError(error) });
    }
  };
}

async function loadPyodideFromCdn(options) {
  let module;
  try {
    module = await import(`${PYODIDE_INDEX_URL}pyodide.mjs`);
  } catch {
    throw new FgxError(
      "NetworkError",
      "Could not download Python (Pyodide) from cdn.jsdelivr.net. Check the connection and reload the page.",
    );
  }
  return module.loadPyodide(options);
}

async function fetchFile(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) {
    throw new FgxError(
      "SetupError",
      `Could not load ${url} (HTTP ${response.status}). Build the fgx wheel first: see web/README.md.`,
    );
  }
  return response;
}

async function fetchBytesFile(url) {
  const response = await fetchFile(url);
  return new Uint8Array(await response.arrayBuffer());
}

async function fetchJsonFile(url) {
  const response = await fetchFile(url);
  try {
    return await response.json();
  } catch {
    throw new FgxError("SetupError", `${url} is not valid JSON.`);
  }
}

function inWorkerScope() {
  return typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope;
}

if (inWorkerScope()) {
  const handleMessage = createWorkerHandler({
    loadPyodide: loadPyodideFromCdn,
    fetchJson: fetchJsonFile,
    fetchBytes: fetchBytesFile,
    wheelsUrl: new URL("../wheels/", import.meta.url).href,
    post: (message) => globalThis.postMessage(message),
  });
  globalThis.addEventListener("message", (event) => {
    void handleMessage(event.data);
  });
}
