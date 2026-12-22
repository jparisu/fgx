/**
 * User interface of the fgx web app.
 *
 * Python runs in apps/experiments/js/worker.js, reached through apps/experiments/js/client.mjs. Every
 * decision about the configuration lives in apps/experiments/js/state.mjs; this module only
 * reads and writes the page.
 */

import { createWorkerClient } from "./client.mjs";
import {
  FgxError,
  PROBLEM_TYPES,
  allowedTypes,
  buildConfiguration,
  checkUpload,
  classChoices,
  classSelect,
  columnSummary,
  createFigureUrl,
  decodeUpload,
  defaultConfiguration,
  describeError,
  downloadName,
  effectiveTask,
  formatSeconds,
  formatValue,
  guessTask,
  initialColumns,
  modelPreset,
  parameterFields,
  resultSummary,
  techniquesForTask,
  updateColumn,
} from "./state.mjs";

const WORKER_URL = new URL("./worker.js", import.meta.url);

function byId(id) {
  const element = document.getElementById(id);
  if (element === null) throw new Error(`The page has no element #${id}.`);
  return element;
}

const ui = {
  settings: byId("settings"),
  form: byId("config-form"),
  sourceBundled: byId("source-bundled"),
  sourceUpload: byId("source-upload"),
  bundledBlock: byId("bundled-block"),
  uploadBlock: byId("upload-block"),
  dataset: byId("dataset"),
  datasetDescription: byId("dataset-description"),
  datasetCredit: byId("dataset-credit"),
  csvFile: byId("csv-file"),
  dataSummary: byId("data-summary"),
  target: byId("target"),
  task: byId("task"),
  taskHint: byId("task-hint"),
  columnsHint: byId("columns-hint"),
  columnsBody: byId("columns-body"),
  missing: byId("missing"),
  scaleNumeric: byId("scale-numeric"),
  maxRows: byId("max-rows"),
  testSize: byId("test-size"),
  model: byId("model"),
  modelParameters: byId("model-parameters"),
  resetParameters: byId("reset-parameters"),
  techniqueList: byId("technique-list"),
  gridSize: byId("grid-size"),
  kernel: byId("kernel"),
  bandwidthFactor: byId("bandwidth-factor"),
  categoricalSmoothing: byId("categorical-smoothing"),
  explainSplit: byId("explain-split"),
  explainRows: byId("explain-rows"),
  classField: byId("class-field"),
  className: byId("class-name"),
  classHint: byId("class-hint"),
  seed: byId("seed"),
  distribution: byId("distribution"),
  format: byId("format"),
  dpi: byId("dpi"),
  width: byId("width"),
  height: byId("height"),
  runButton: byId("run-button"),
  stopButton: byId("stop-button"),
  progress: byId("progress"),
  status: byId("status"),
  elapsed: byId("elapsed"),
  formErrors: byId("form-errors"),
  formErrorList: byId("form-error-list"),
  error: byId("error"),
  errorTitle: byId("error-title"),
  errorMessage: byId("error-message"),
  errorType: byId("error-type"),
  result: byId("result"),
  figure: byId("figure"),
  figureCaption: byId("figure-caption"),
  download: byId("download"),
  openFigure: byId("open-figure"),
  summary: byId("summary"),
  warningsBlock: byId("warnings-block"),
  warnings: byId("warnings"),
  resultCredit: byId("result-credit"),
  copyCode: byId("copy-code"),
  copyStatus: byId("copy-status"),
  pythonCode: byId("python-code"),
  fgxVersion: byId("fgx-version"),
  creditsBlock: byId("credits-block"),
  datasetCredits: byId("dataset-credits"),
};

/** Element id of each form field named in validation errors. */
const FIELD_IDS = Object.freeze({
  dataset: "dataset",
  upload: "csv-file",
  target: "target",
  task: "task",
  missing: "missing",
  maxRows: "max-rows",
  testSize: "test-size",
  scaleNumeric: "scale-numeric",
  model: "model",
  explainSplit: "explain-split",
  explainRows: "explain-rows",
  gridSize: "grid-size",
  kernel: "kernel",
  bandwidthFactor: "bandwidth-factor",
  categoricalSmoothing: "categorical-smoothing",
  className: "class-name",
  distribution: "distribution",
  seed: "seed",
  format: "format",
  dpi: "dpi",
  width: "width",
  height: "height",
});

const PARAMETER_HINTS = Object.freeze({
  null: "Empty: None.",
  list: "Numbers separated by commas.",
  json: "A JSON value.",
});

const state = {
  client: null,
  ready: null,
  options: null,
  source: "bundled",
  upload: null,
  profile: null,
  profileKey: null,
  profiles: new Map(),
  profileToken: 0,
  columns: [],
  columnInputs: new Map(),
  parameterInputs: [],
  parameterKey: null,
  techniqueTask: null,
  classNames: { key: null, names: [] },
  figureUrl: null,
  invalid: [],
  running: false,
  runStarted: 0,
  stage: "",
  timer: null,
};

// ---------------------------------------------------------------- messages

function setStatus(text, busy = false) {
  ui.status.textContent = text;
  ui.progress.hidden = !busy;
}

function showProgress(message) {
  state.stage = message.message;
  setStatus(state.stage, true);
}

function showError(error, title = "fgx could not finish.") {
  const { type, message } = describeError(error);
  ui.errorTitle.textContent = title;
  ui.errorMessage.textContent = message;
  ui.errorType.textContent = type;
  ui.error.hidden = false;
}

function clearMessages() {
  ui.error.hidden = true;
  ui.formErrors.hidden = true;
  ui.formErrorList.replaceChildren();
  for (const element of state.invalid) element.removeAttribute("aria-invalid");
  state.invalid = [];
}

function fieldElement(field) {
  if (field.startsWith("column:")) {
    return state.columnInputs.get(field.slice("column:".length)) ?? null;
  }
  if (field.startsWith("parameter:")) {
    const name = field.slice("parameter:".length);
    return state.parameterInputs.find((entry) => entry.field.name === name)?.input ?? null;
  }
  if (field === "columns") {
    return ui.columnsBody.querySelector("input:not(:disabled), select:not(:disabled)");
  }
  if (field === "techniques") return ui.techniqueList.querySelector("input");
  return FIELD_IDS[field] ? document.getElementById(FIELD_IDS[field]) : null;
}

function showFormErrors(errors) {
  ui.formErrorList.replaceChildren();
  for (const { field, message } of errors) {
    const item = document.createElement("li");
    const element = fieldElement(field);
    if (element) {
      element.setAttribute("aria-invalid", "true");
      state.invalid.push(element);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "link-button";
      button.textContent = message;
      button.addEventListener("click", () => element.focus());
      item.append(button);
    } else {
      item.textContent = message;
    }
    ui.formErrorList.append(item);
  }
  ui.formErrors.hidden = false;
  setStatus("Some settings need a fix before running.");
}

// ------------------------------------------------------------------ worker

function resetWorker(reason = "Stopped.") {
  state.client?.terminate(reason);
  state.client = null;
  state.ready = null;
}

function ready() {
  if (state.ready === null) {
    let client;
    try {
      client = createWorkerClient(new Worker(WORKER_URL, { type: "module" }));
    } catch (error) {
      return Promise.reject(error);
    }
    state.client = client;
    state.ready = client
      .request("init", {}, { onProgress: showProgress })
      .then(() => client)
      .catch((error) => {
        if (state.client === client) resetWorker();
        throw error;
      });
  }
  return state.ready;
}

async function request(type, payload) {
  const client = await ready();
  try {
    return await client.request(type, payload, { onProgress: showProgress });
  } catch (error) {
    if (error instanceof FgxError && error.type === "WorkerError" && state.client === client) {
      resetWorker();
    }
    throw error;
  }
}

// ----------------------------------------------------------------- options

function fillSelect(select, entries) {
  select.replaceChildren(...entries.map(([value, text]) => new Option(text, value)));
}

function capitalize(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function applyOptions(options) {
  state.options = options;
  ui.fgxVersion.textContent = `fgx ${options.version}`;

  ui.dataset.replaceChildren();
  for (const task of PROBLEM_TYPES) {
    const group = document.createElement("optgroup");
    group.label = capitalize(task);
    for (const dataset of options.datasets.filter((item) => item.task === task)) {
      group.append(new Option(dataset.label, dataset.name));
    }
    if (group.children.length > 0) ui.dataset.append(group);
  }
  fillSelect(ui.model, options.models.map((model) => [model.name, model.label]));
  fillSelect(ui.kernel, options.kernels.map((kernel) => [kernel, capitalize(kernel)]));

  const credits = options.datasets
    .filter((dataset) => dataset.credit)
    .map((dataset) => {
      const item = document.createElement("li");
      const name = document.createElement("strong");
      name.textContent = dataset.label;
      item.append(name, `: ${dataset.credit}`);
      return item;
    });
  ui.datasetCredits.replaceChildren(...credits);
  ui.creditsBlock.hidden = credits.length === 0;

  applyDefaults(defaultConfiguration(options.defaults ?? {}));
}

function applyDefaults(configuration) {
  const datasets = [...ui.dataset.options].map((option) => option.value);
  if (datasets.includes(configuration.dataset)) {
    ui.dataset.value = configuration.dataset;
  }
  ui.task.value = configuration.task;
  ui.missing.value = configuration.missing;
  ui.maxRows.value = formatValue(configuration.max_rows);
  ui.testSize.value = formatValue(configuration.test_size);
  ui.scaleNumeric.value =
    configuration.scale_numeric === null ? "auto" : configuration.scale_numeric ? "yes" : "no";
  ui.model.value = configuration.model;
  ui.explainSplit.value = configuration.explain_split;
  ui.explainRows.value = formatValue(configuration.explain_rows);
  ui.gridSize.value = formatValue(configuration.grid_size);
  ui.kernel.value = configuration.kernel;
  ui.bandwidthFactor.value = formatValue(configuration.bandwidth_factor);
  ui.categoricalSmoothing.value = formatValue(configuration.categorical_smoothing);
  ui.distribution.checked = configuration.distribution;
  ui.seed.value = formatValue(configuration.seed);
  ui.format.value = configuration.format;
  ui.dpi.value = formatValue(configuration.dpi);
  ui.width.value = formatValue(configuration.width);
  ui.height.value = formatValue(configuration.height);
  describeDataset();
}

function describeDataset() {
  const dataset = state.options?.datasets.find((item) => item.name === ui.dataset.value);
  ui.datasetDescription.textContent = dataset?.description ?? "";
  ui.datasetCredit.textContent = dataset?.credit ? `Credit: ${dataset.credit}` : "";
}

// -------------------------------------------------------------------- data

function setSource(source) {
  state.source = source;
  ui.bundledBlock.hidden = source !== "bundled";
  ui.uploadBlock.hidden = source !== "upload";
  clearMessages();
  if (source === "bundled" || state.upload !== null) {
    void loadProfile();
  } else {
    clearProfile("Choose a CSV file.");
  }
}

async function onFileChosen() {
  clearMessages();
  const file = ui.csvFile.files?.[0];
  if (!file) return;
  const problem = checkUpload(file);
  if (problem) {
    state.upload = null;
    clearProfile("");
    showFormErrors([{ field: "upload", message: problem }]);
    return;
  }
  let text;
  try {
    text = decodeUpload(await file.arrayBuffer(), file.name);
  } catch (error) {
    if (!(error instanceof FgxError)) {
      showError(error, "The file could not be read.");
      return;
    }
    state.upload = null;
    clearProfile("");
    showFormErrors([{ field: "upload", message: error.message }]);
    return;
  }
  if (state.upload) state.profiles.delete(state.upload.key);
  state.upload = {
    key: `upload:${file.name}:${file.size}:${file.lastModified}`,
    filename: file.name,
    csvText: text,
  };
  await loadProfile();
}

function clearProfile(message) {
  state.profileToken += 1;
  state.profile = null;
  state.profileKey = null;
  state.columns = [];
  ui.target.replaceChildren();
  ui.dataSummary.textContent = message;
  refreshForTarget();
  updateRunButton();
}

async function loadProfile() {
  const key = state.source === "bundled" ? `dataset:${ui.dataset.value}` : state.upload?.key;
  if (!key) return;
  state.profileToken += 1;
  const token = state.profileToken;
  state.profile = null;
  updateRunButton();
  try {
    let profile = state.profiles.get(key);
    if (profile === undefined) {
      setStatus("Reading the data.", true);
      profile =
        state.source === "bundled"
          ? await request("profileDataset", { name: ui.dataset.value })
          : await request("profileCsv", {
              text: state.upload.csvText,
              filename: state.upload.filename,
            });
      state.profiles.set(key, profile);
    }
    if (token !== state.profileToken) return;
    applyProfile(profile, key);
    if (!state.running) setStatus("Ready. Press Run to train the model and draw the explanations.");
  } catch (error) {
    if (token !== state.profileToken) return;
    if (error instanceof FgxError && error.type === "Stopped") {
      void loadProfile();
      return;
    }
    clearProfile("");
    setStatus("The data could not be read.");
    showError(error, "The data could not be read.");
  }
}

function applyProfile(profile, key) {
  state.profile = profile;
  state.profileKey = key;
  state.columns = initialColumns(profile);
  const rows = profile.n_rows.toLocaleString("en");
  const size = `${rows} rows, ${profile.n_columns.toLocaleString("en")} columns.`;
  ui.dataSummary.textContent = state.source === "upload" ? `${state.upload.filename}: ${size}` : size;

  const options = profile.target ? [] : [new Option("Choose the target column", "")];
  options.push(...profile.columns.map((column) => new Option(column.name, column.name)));
  ui.target.replaceChildren(...options);
  ui.target.value = profile.target ?? "";
  refreshForTarget();
  updateRunButton();
}

// ----------------------------------------------------------------- columns

function currentTarget() {
  return ui.target.value || null;
}

function currentTask() {
  return effectiveTask(ui.task.value, state.profile, currentTarget());
}

function refreshForTarget() {
  renderColumns();
  renderTask();
  if (state.options) {
    renderTechniques();
    renderParameters();
    renderClassChoices();
  }
}

function makeCheckbox(id, label, checked, disabled) {
  const input = document.createElement("input");
  input.type = "checkbox";
  input.id = id;
  input.checked = checked;
  input.disabled = disabled;
  input.setAttribute("aria-label", label);
  return input;
}

function cell(child) {
  const element = document.createElement("td");
  element.append(child);
  return element;
}

function changeColumn(name, changes) {
  state.columns = updateColumn(state.columns, name, changes);
  renderColumns();
}

function renderColumns() {
  const activeId = document.activeElement?.id ?? "";
  const target = currentTarget();
  ui.columnsBody.replaceChildren();
  state.columnInputs = new Map();

  state.columns.forEach((column, index) => {
    const isTarget = column.name === target;
    const row = document.createElement("tr");
    row.classList.toggle("is-target", isTarget);
    row.classList.toggle("is-dropped", column.drop && !isTarget);

    const header = document.createElement("th");
    header.scope = "row";
    const name = document.createElement("span");
    name.className = "column-name";
    name.textContent = column.name;
    header.append(name);
    if (isTarget) {
      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = "target";
      header.append(" ", badge);
    }
    const meta = document.createElement("span");
    meta.className = "column-meta";
    meta.textContent = columnSummary(column);
    header.append(meta);

    const explain = makeCheckbox(
      `column-${index}-explain`,
      `Explain ${column.name}`,
      column.explain,
      isTarget || column.drop,
    );
    explain.addEventListener("change", () => changeColumn(column.name, { explain: explain.checked }));

    const type = document.createElement("select");
    type.id = `column-${index}-type`;
    type.setAttribute("aria-label", `Type of ${column.name}`);
    for (const option of allowedTypes(column)) type.append(new Option(option, option));
    type.value = column.type;
    type.disabled = isTarget || column.drop;
    type.addEventListener("change", () => changeColumn(column.name, { type: type.value }));

    const period = document.createElement("input");
    period.type = "number";
    period.id = `column-${index}-period`;
    period.min = "0";
    period.step = "any";
    period.inputMode = "decimal";
    period.className = "period";
    period.placeholder = column.type === "cyclic" ? "e.g. 12" : "";
    period.value = column.period;
    period.disabled = isTarget || column.drop || column.type !== "cyclic";
    period.setAttribute("aria-label", `Period of ${column.name}`);
    period.addEventListener("input", () => {
      const text = period.validity.badInput ? "?" : period.value;
      state.columns = updateColumn(state.columns, column.name, { period: text });
    });

    const drop = makeCheckbox(`column-${index}-drop`, `Drop ${column.name}`, column.drop, isTarget);
    drop.addEventListener("change", () => changeColumn(column.name, { drop: drop.checked }));

    row.append(header, cell(explain), cell(type), cell(period), cell(drop));
    ui.columnsBody.append(row);
    state.columnInputs.set(column.name, column.type === "cyclic" ? period : type);
  });

  if (activeId.startsWith("column-")) document.getElementById(activeId)?.focus();
  renderColumnsHint();
}

function renderColumnsHint() {
  if (state.columns.length === 0) {
    ui.columnsHint.textContent = "Load data to list its columns.";
    return;
  }
  const target = currentTarget();
  const count = state.columns.filter(
    (column) => column.explain && !column.drop && column.name !== target,
  ).length;
  ui.columnsHint.textContent =
    count === 0
      ? "Tick Explain on the columns to explain. With none ticked, fgx picks up to 3."
      : `${count} column${count === 1 ? "" : "s"} to explain. Each one adds a column to the figure.`;
}

// ---------------------------------------------------- task, model, techniques

function renderTask() {
  if (ui.task.value !== "auto") {
    ui.taskHint.textContent = "";
    return;
  }
  const guess = guessTask(state.profile, currentTarget());
  ui.taskHint.textContent = guess
    ? `Auto: ${guess}, judged from the target column.`
    : "Auto: judged from the target column.";
}

function renderTechniques(force = false) {
  const task = currentTask();
  if (!force && state.techniqueTask === task) return;
  state.techniqueTask = task;
  const items = techniquesForTask(state.options, task).map((technique, index) => {
    const label = document.createElement("label");
    label.className = "inline";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.id = `technique-${index}`;
    input.value = technique.name;
    input.checked = technique.default;
    input.addEventListener("change", renderClassChoices);
    label.append(input, ` ${technique.label}`);
    return label;
  });
  ui.techniqueList.replaceChildren(...items);
}

function renderParameters(force = false) {
  const task = currentTask();
  const key = `${ui.model.value}:${task}`;
  if (!force && state.parameterKey === key) return;
  state.parameterKey = key;
  const fields = parameterFields(modelPreset(state.options, ui.model.value), task);
  state.parameterInputs = [];
  const items = fields.map((field, index) => {
    const wrapper = document.createElement("div");
    const input = document.createElement("input");
    input.id = `parameter-${index}`;
    const label = document.createElement("label");
    label.htmlFor = input.id;
    const name = document.createElement("code");
    name.textContent = field.name;
    if (field.kind === "boolean") {
      input.type = "checkbox";
      input.checked = field.checked;
      label.className = "inline";
      label.append(input, " ", name);
      wrapper.append(label);
    } else {
      input.type = "text";
      input.value = field.text;
      input.autocomplete = "off";
      input.spellcheck = false;
      if (field.kind === "number") input.inputMode = "decimal";
      label.append(name);
      wrapper.append(label, input);
      const hintText = PARAMETER_HINTS[field.kind];
      if (hintText) {
        const hint = document.createElement("p");
        hint.className = "hint";
        hint.id = `${input.id}-hint`;
        hint.textContent = hintText;
        input.setAttribute("aria-describedby", hint.id);
        wrapper.append(hint);
      }
    }
    state.parameterInputs.push({ field, input });
    return wrapper;
  });
  if (items.length === 0) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "This preset has no parameters to set.";
    items.push(empty);
  }
  ui.modelParameters.replaceChildren(...items);
}

function renderClassChoices() {
  const classification = currentTask() === "classification";
  ui.classField.hidden = !classification;
  if (!classification) {
    ui.className.replaceChildren();
    return;
  }
  const target = currentTarget();
  const key = `${state.profileKey}|${target}`;
  const names = state.classNames.key === key ? state.classNames.names : [];
  const choices = classChoices(state.profile, target, names);
  const field = classSelect(choices, checkedTechniques(), state.options);
  const previous = ui.className.value;
  ui.className.replaceChildren(
    new Option(field.emptyLabel, ""),
    ...choices.map((choice) => new Option(choice, choice)),
  );
  ui.className.value = choices.includes(previous) ? previous : "";
  ui.className.disabled = field.disabled;
  ui.classHint.textContent = field.hint;
}

function checkedTechniques() {
  return [...ui.techniqueList.querySelectorAll("input:checked")].map((input) => input.value);
}

// --------------------------------------------------------------------- run

function numberText(input) {
  return input.validity.badInput ? "?" : input.value;
}

function readForm() {
  return {
    source: state.source,
    dataset: ui.dataset.value,
    upload: state.upload,
    target: ui.target.value,
    task: ui.task.value,
    columns: state.columns,
    missing: ui.missing.value,
    maxRows: numberText(ui.maxRows),
    testSize: numberText(ui.testSize),
    scaleNumeric: ui.scaleNumeric.value,
    model: ui.model.value,
    parameters: state.parameterInputs.map(({ field, input }) => ({
      ...field,
      text: input.value,
      checked: input.checked,
    })),
    techniques: checkedTechniques(),
    explainSplit: ui.explainSplit.value,
    explainRows: numberText(ui.explainRows),
    gridSize: numberText(ui.gridSize),
    kernel: ui.kernel.value,
    bandwidthFactor: numberText(ui.bandwidthFactor),
    categoricalSmoothing: numberText(ui.categoricalSmoothing),
    className: ui.classField.hidden ? "" : ui.className.value,
    distribution: ui.distribution.checked,
    seed: numberText(ui.seed),
    format: ui.format.value,
    dpi: numberText(ui.dpi),
    width: numberText(ui.width),
    height: numberText(ui.height),
  };
}

function updateRunButton() {
  ui.runButton.disabled = state.running || state.profile === null;
}

function setRunning(running) {
  state.running = running;
  ui.stopButton.hidden = !running;
  ui.runButton.textContent = running ? "Running…" : "Run";
  ui.result.setAttribute("aria-busy", String(running));
  updateRunButton();
}

function showElapsed() {
  ui.elapsed.textContent = `${Math.round((Date.now() - state.runStarted) / 1000)} s`;
}

async function onSubmit(event) {
  event.preventDefault();
  if (state.running) return;
  clearMessages();
  if (state.profile === null) {
    const field = state.source === "upload" ? "upload" : "dataset";
    showFormErrors([{ field, message: "Load the data first." }]);
    return;
  }
  const form = readForm();
  let built;
  try {
    built = buildConfiguration(form, { options: state.options, profile: state.profile });
  } catch (error) {
    showError(error, "The settings could not be read.");
    return;
  }
  if (built.errors.length > 0) {
    showFormErrors(built.errors);
    return;
  }

  const profileKey = state.profileKey;
  setRunning(true);
  state.runStarted = Date.now();
  state.stage = "Waiting for Python.";
  setStatus(state.stage, true);
  showElapsed();
  state.timer = setInterval(showElapsed, 1000);
  try {
    const result = await request("run", {
      configuration: built.configuration,
      csvText: form.source === "upload" ? form.upload.csvText : null,
    });
    showResult(result, form, profileKey);
    setStatus(`Done in ${formatSeconds(result.elapsed_seconds)}.`);
  } catch (error) {
    if (error instanceof FgxError && error.type === "Stopped") {
      setStatus("Stopped. Python restarts for the next run.");
    } else {
      setStatus("The run failed.");
      showError(error);
    }
  } finally {
    clearInterval(state.timer);
    state.timer = null;
    ui.elapsed.textContent = "";
    setRunning(false);
  }
}

function onStop() {
  resetWorker("Stopped.");
  ready()
    .then(() => {
      if (!state.running) setStatus("Ready. Press Run to train the model and draw the explanations.");
    })
    .catch((error) => {
      setStatus("Python could not restart.");
      showError(error, "Python could not restart.");
    });
}

function showResult(result, form, profileKey) {
  const url = createFigureUrl(result);
  if (state.figureUrl) URL.revokeObjectURL(state.figureUrl);
  state.figureUrl = url;

  const features = result.features.join(", ");
  ui.figure.src = url;
  ui.figure.alt = `Explanation figure of ${result.target} for ${features}.`;
  ui.figureCaption.textContent =
    `${capitalize(result.problem_type)} of ${result.target}, explained by ${features}.`;
  ui.download.href = url;
  const sourceName = form.source === "upload" ? form.upload.filename : form.dataset;
  ui.download.download = downloadName(result, sourceName);
  ui.openFigure.href = url;

  const rows = resultSummary(result, state.options).flatMap(([label, value]) => {
    const term = document.createElement("dt");
    term.textContent = label;
    const detail = document.createElement("dd");
    detail.textContent = value;
    return [term, detail];
  });
  ui.summary.replaceChildren(...rows);

  const warnings = (result.warnings ?? []).map((warning) => {
    const item = document.createElement("li");
    item.textContent = warning;
    return item;
  });
  ui.warnings.replaceChildren(...warnings);
  ui.warningsBlock.hidden = warnings.length === 0;

  ui.resultCredit.textContent = result.credit ? `Data credit: ${result.credit}` : "";
  ui.resultCredit.hidden = !result.credit;
  ui.pythonCode.textContent = result.python_code ?? "";
  ui.copyStatus.textContent = "";

  state.classNames = { key: `${profileKey}|${result.target}`, names: result.class_names ?? [] };
  renderClassChoices();
  ui.result.hidden = false;
}

async function copyCode() {
  try {
    await navigator.clipboard.writeText(ui.pythonCode.textContent);
    ui.copyStatus.textContent = "Copied.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(ui.pythonCode);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    ui.copyStatus.textContent = "The browser blocked copying. The code is selected: press Ctrl+C or ⌘C.";
  }
}

// ------------------------------------------------------------------ events

function bindEvents() {
  ui.form.addEventListener("submit", (event) => void onSubmit(event));
  ui.stopButton.addEventListener("click", onStop);
  ui.sourceBundled.addEventListener("change", () => setSource("bundled"));
  ui.sourceUpload.addEventListener("change", () => setSource("upload"));
  ui.dataset.addEventListener("change", () => {
    describeDataset();
    void loadProfile();
  });
  ui.csvFile.addEventListener("change", () => void onFileChosen());
  ui.target.addEventListener("change", refreshForTarget);
  ui.task.addEventListener("change", () => {
    renderTask();
    renderTechniques();
    renderParameters();
    renderClassChoices();
  });
  ui.model.addEventListener("change", () => renderParameters());
  ui.resetParameters.addEventListener("click", () => renderParameters(true));
  ui.copyCode.addEventListener("click", () => void copyCode());
  const pageError = "Something went wrong in the page.";
  window.addEventListener("error", (event) => showError(event.error ?? event.message, pageError));
  window.addEventListener("unhandledrejection", (event) => showError(event.reason, pageError));
}

async function start() {
  if (typeof Worker === "undefined" || typeof WebAssembly !== "object") {
    setStatus("This browser cannot run the app.");
    const message =
      "The app needs Web Workers and WebAssembly. Use a recent Chrome, Edge, Firefox or Safari.";
    showError(new FgxError("UnsupportedBrowser", message), "Unsupported browser");
    return;
  }
  bindEvents();
  renderColumnsHint();
  setStatus("Loading Python in your browser. The first time takes 10-20 s.", true);
  try {
    applyOptions(await request("options", {}));
  } catch (error) {
    setStatus("Python could not start. Reload the page to try again.");
    showError(error, "Python could not start.");
    return;
  }
  ui.settings.disabled = false;
  await loadProfile();
}

void start();
