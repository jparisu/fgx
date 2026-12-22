/**
 * Pure helpers of the fgx web app.
 *
 * No DOM and no worker access, so every function runs under `node --test`.
 * The configuration mapping is the one read by `fgx._applying.json_api.run_json`.
 */

export const TASKS = Object.freeze(["auto", "regression", "classification"]);
export const PROBLEM_TYPES = Object.freeze(["regression", "classification"]);
export const COLUMN_TYPES = Object.freeze(["numerical", "categorical", "cyclic"]);
export const KERNELS = Object.freeze(["gaussian", "epanechnikov", "triangular", "uniform"]);
export const FORMATS = Object.freeze(["png", "svg"]);
export const MEDIA_TYPES = Object.freeze({ png: "image/png", svg: "image/svg+xml" });
export const MISSING_STRATEGIES = Object.freeze(["impute", "drop"]);
export const EXPLAIN_SPLITS = Object.freeze(["test", "train", "all"]);
export const SCALE_CHOICES = Object.freeze({ auto: null, yes: true, no: false });

/** Largest accepted upload, in bytes. */
export const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;

/** Largest seed accepted by NumPy's legacy seeding. */
export const MAX_SEED = 2 ** 32 - 1;

/** A numeric target with at most this many distinct integer values looks like classes. */
export const CLASSIFICATION_MAX_LEVELS = 10;

function deepFreeze(value) {
  if (value !== null && typeof value === "object") {
    Object.values(value).forEach(deepFreeze);
    Object.freeze(value);
  }
  return value;
}

/** Default value of every key of the configuration mapping. */
export const DEFAULT_CONFIGURATION = deepFreeze({
  dataset: "bike_sharing",
  target: null,
  task: "auto",
  features: [],
  categorical_features: [],
  cyclic_features: {},
  drop_columns: [],
  missing: "impute",
  max_rows: 2000,
  test_size: 0.3,
  explain_split: "test",
  explain_rows: 300,
  model: "random_forest",
  model_parameters: {},
  scale_numeric: null,
  techniques: null,
  grid_size: 50,
  kernel: "gaussian",
  bandwidth_factor: 1.0,
  categorical_smoothing: 0.1,
  class_name: null,
  distribution: true,
  format: "png",
  dpi: 110,
  width: null,
  height: null,
  seed: 0,
});

/** Range rules of the numeric configuration keys. */
const NUMBER_RULES = Object.freeze({
  max_rows: { label: "Max rows", integer: true, min: 10, nullable: true },
  test_size: { label: "Test size", min: 0, max: 1, maxExclusive: true },
  explain_rows: { label: "Max rows to explain", integer: true, min: 1, nullable: true },
  grid_size: { label: "Grid size", integer: true, min: 2, max: 500 },
  bandwidth_factor: { label: "Bandwidth factor", min: 0, minExclusive: true },
  categorical_smoothing: { label: "Categorical smoothing", min: 0, max: 1 },
  dpi: { label: "DPI", integer: true, min: 30, max: 600 },
  width: { label: "Width", min: 0, minExclusive: true, max: 50, nullable: true },
  height: { label: "Height", min: 0, minExclusive: true, max: 50, nullable: true },
  seed: { label: "Seed", integer: true, min: 0, max: MAX_SEED },
});

/** Numeric form fields: [form field, configuration key]. */
const NUMBER_FIELDS = Object.freeze([
  ["maxRows", "max_rows"],
  ["testSize", "test_size"],
  ["explainRows", "explain_rows"],
  ["gridSize", "grid_size"],
  ["bandwidthFactor", "bandwidth_factor"],
  ["categoricalSmoothing", "categorical_smoothing"],
  ["dpi", "dpi"],
  ["width", "width"],
  ["height", "height"],
  ["seed", "seed"],
]);

/** Form field that holds each configuration key, to point errors at an input. */
const FIELD_OF_KEY = Object.freeze({
  dataset: "dataset",
  target: "target",
  task: "task",
  features: "columns",
  categorical_features: "columns",
  cyclic_features: "columns",
  drop_columns: "columns",
  missing: "missing",
  max_rows: "maxRows",
  test_size: "testSize",
  explain_split: "explainSplit",
  explain_rows: "explainRows",
  model: "model",
  model_parameters: "model",
  scale_numeric: "scaleNumeric",
  techniques: "techniques",
  grid_size: "gridSize",
  kernel: "kernel",
  bandwidth_factor: "bandwidthFactor",
  categorical_smoothing: "categoricalSmoothing",
  class_name: "className",
  distribution: "distribution",
  format: "format",
  dpi: "dpi",
  width: "width",
  height: "height",
  seed: "seed",
});

const DECIMAL = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
const INTEGER_TEXT = /^[+-]?\d+(\.0+)?$/;
const NONE_WORDS = new Set(["none", "null"]);
const WHEEL_NAME = /^fgx-[A-Za-z0-9_.+!-]+\.whl$/;
const COLUMN_CHANGES = new Set(["explain", "type", "period", "drop"]);

/** Error with a type name, as reported by fgx or by the web app. */
export class FgxError extends Error {
  /**
   * @param {string} type Short error name, for example "ValueError".
   * @param {string} message Readable message.
   */
  constructor(type, message) {
    super(message);
    this.name = "FgxError";
    this.type = type;
  }
}

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isStringArray(value) {
  return Array.isArray(value) && value.every((item) => typeof item === "string" && item !== "");
}

function sameValue(left, right) {
  return JSON.stringify(left) === JSON.stringify(right);
}

function sameMembers(left, right) {
  return left.length === right.length && left.every((item) => right.includes(item));
}

function uniqueStrings(values) {
  return [...new Set(values.map((value) => String(value)))];
}

function rangeText({ min, max, minExclusive = false, maxExclusive = false }) {
  if (min !== undefined && max !== undefined && !minExclusive && !maxExclusive) {
    return `between ${min} and ${max}`;
  }
  const parts = [];
  if (min !== undefined) parts.push(minExclusive ? `greater than ${min}` : `at least ${min}`);
  if (max !== undefined) parts.push(maxExclusive ? `less than ${max}` : `at most ${max}`);
  return parts.join(" and ");
}

function numberProblem(value, rule) {
  if (value === null) return rule.nullable ? null : `${rule.label} is required.`;
  if (typeof value !== "number" || !Number.isFinite(value)) return `${rule.label} must be a number.`;
  if (rule.integer && !Number.isInteger(value)) return `${rule.label} must be a whole number.`;
  const belowMin =
    rule.min !== undefined && (rule.minExclusive ? value <= rule.min : value < rule.min);
  const aboveMax =
    rule.max !== undefined && (rule.maxExclusive ? value >= rule.max : value > rule.max);
  return belowMin || aboveMax ? `${rule.label} must be ${rangeText(rule)}.` : null;
}

/**
 * Return a fresh configuration with the default of every key.
 *
 * @param {object} [defaults] Values that replace the built-in defaults, such as
 *   the `defaults` mapping of `options_json`. Unknown keys are ignored.
 * @returns {object} A new configuration mapping, safe to modify.
 */
export function defaultConfiguration(defaults = {}) {
  if (!isPlainObject(defaults)) throw new TypeError("defaults must be an object");
  const configuration = structuredClone(DEFAULT_CONFIGURATION);
  for (const [key, value] of Object.entries(defaults)) {
    if (Object.hasOwn(configuration, key)) configuration[key] = structuredClone(value);
  }
  return configuration;
}

/**
 * Return the text an input shows for a value.
 *
 * @param {*} value A configuration or model parameter value.
 * @returns {string} "" for null, "64, 32" for a list of numbers, JSON for other objects.
 */
export function formatValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value) && value.every((item) => typeof item === "number")) {
    return value.join(", ");
  }
  return JSON.stringify(value);
}

/**
 * Parse the text of a numeric input.
 *
 * @param {string} text Input text.
 * @param {{label: string, integer?: boolean, optional?: boolean}} spec Field label,
 *   whether only whole numbers are valid and whether empty text means null.
 * @returns {{value: (number|null), error: (string|null)}} The number, or an error message.
 */
export function parseNumberField(text, { label, integer = false, optional = false } = {}) {
  if (typeof label !== "string" || label === "") throw new TypeError("label is required");
  const trimmed = String(text ?? "").trim();
  if (trimmed === "") {
    return optional ? { value: null, error: null } : { value: null, error: `${label} is required.` };
  }
  if (!DECIMAL.test(trimmed)) return { value: null, error: `${label} must be a number.` };
  const value = Number(trimmed);
  if (!Number.isFinite(value)) return { value: null, error: `${label} must be a finite number.` };
  if (integer && !Number.isInteger(value)) {
    return { value: null, error: `${label} must be a whole number.` };
  }
  return { value, error: null };
}

/**
 * Check a configuration mapping. Omitted keys take their defaults.
 *
 * @param {object} configuration Configuration mapping.
 * @param {object|null} [options] Result of `options_json`, to check names of
 *   datasets, models, techniques and kernels.
 * @returns {{key: string, message: string}[]} One entry per problem; empty when valid.
 */
export function validateConfiguration(configuration, options = null) {
  if (!isPlainObject(configuration)) throw new TypeError("configuration must be an object");
  const errors = [];
  const add = (key, message) => errors.push({ key, message });
  for (const key of Object.keys(configuration)) {
    if (!Object.hasOwn(DEFAULT_CONFIGURATION, key)) add(key, `Unknown setting "${key}".`);
  }
  const config = { ...defaultConfiguration(), ...configuration };

  if (config.dataset !== null) {
    if (typeof config.dataset !== "string" || config.dataset === "") {
      add("dataset", "Choose a dataset.");
    } else if (options && !options.datasets.some((item) => item.name === config.dataset)) {
      add("dataset", `Unknown dataset "${config.dataset}".`);
    }
  }
  if (config.target !== null && (typeof config.target !== "string" || config.target === "")) {
    add("target", "Choose the target column.");
  }
  if (!TASKS.includes(config.task)) add("task", "Task must be auto, regression or classification.");

  for (const key of ["features", "categorical_features", "drop_columns"]) {
    if (!isStringArray(config[key])) add(key, "Column names must be a list of text values.");
  }
  if (!isPlainObject(config.cyclic_features)) {
    add("cyclic_features", "Cyclic columns must map each column to its period.");
  } else {
    for (const [name, period] of Object.entries(config.cyclic_features)) {
      if (typeof period !== "number" || !Number.isFinite(period) || period <= 0) {
        add("cyclic_features", `Period of "${name}" must be a number greater than 0.`);
      }
    }
  }
  if (isStringArray(config.features) && isStringArray(config.drop_columns)) {
    for (const name of config.features.filter((item) => config.drop_columns.includes(item))) {
      add("features", `"${name}" cannot be both explained and dropped.`);
    }
  }
  if (isStringArray(config.categorical_features) && isPlainObject(config.cyclic_features)) {
    for (const name of config.categorical_features) {
      if (Object.hasOwn(config.cyclic_features, name)) {
        add("categorical_features", `"${name}" cannot be both categorical and cyclic.`);
      }
    }
  }
  if (typeof config.target === "string" && config.target !== "") {
    const listed = [config.features, config.drop_columns].filter(isStringArray).flat();
    if (listed.includes(config.target)) {
      add("features", `The target "${config.target}" cannot be explained or dropped.`);
    }
  }

  if (!MISSING_STRATEGIES.includes(config.missing)) {
    add("missing", "Missing values must be impute or drop.");
  }
  for (const [key, rule] of Object.entries(NUMBER_RULES)) {
    const problem = numberProblem(config[key], rule);
    if (problem) add(key, problem);
  }
  if (!EXPLAIN_SPLITS.includes(config.explain_split)) {
    add("explain_split", "Rows to explain must come from test, train or all rows.");
  } else if (config.explain_split === "test" && config.test_size === 0) {
    add("explain_split", "With a test size of 0 there are no test rows. Explain the train rows or all rows.");
  }

  if (typeof config.model !== "string" || config.model === "") {
    add("model", "Choose a model.");
  } else if (options && !options.models.some((item) => item.name === config.model)) {
    add("model", `Unknown model "${config.model}".`);
  }
  if (!isPlainObject(config.model_parameters)) {
    add("model_parameters", "Model parameters must map names to values.");
  }
  if (config.scale_numeric !== null && typeof config.scale_numeric !== "boolean") {
    add("scale_numeric", "Scale numeric columns must be auto, yes or no.");
  }

  if (config.techniques !== null) {
    if (!isStringArray(config.techniques) || config.techniques.length === 0) {
      add("techniques", "Choose at least one technique.");
    } else if (options && PROBLEM_TYPES.includes(config.task)) {
      const known = techniquesForTask(options, config.task).map((item) => item.name);
      for (const name of config.techniques.filter((item) => !known.includes(item))) {
        add("techniques", `"${name}" is not a ${config.task} technique.`);
      }
    }
  }
  const kernels = options?.kernels ?? KERNELS;
  if (!kernels.includes(config.kernel)) add("kernel", `Kernel must be one of ${kernels.join(", ")}.`);
  if (config.class_name !== null) {
    if (typeof config.class_name !== "string" || config.class_name === "") {
      add("class_name", "Class must be a class name or empty.");
    } else if (config.task === "regression") {
      add("class_name", "A class only applies to classification.");
    }
  }
  if (typeof config.distribution !== "boolean") add("distribution", "Distribution row must be on or off.");
  if (!FORMATS.includes(config.format)) add("format", "Format must be png or svg.");
  return errors;
}

/**
 * Build the configuration mapping from the form state.
 *
 * Text inputs are parsed here; the result is then checked with
 * {@link validateConfiguration}. The techniques become null when they are the
 * task defaults, only model parameters that differ from the preset are kept,
 * and the class is kept only when a technique of one class draws it.
 *
 * @param {object} form Form state: `source` ("bundled"|"upload"), `dataset`,
 *   `upload` ({filename, csvText}), `target`, `task`, `columns` (see
 *   {@link initialColumns}), `missing`, `maxRows`, `testSize`, `scaleNumeric`
 *   ("auto"|"yes"|"no"), `model`, `parameters` (see {@link parameterFields},
 *   with the current `text` or `checked`), `techniques` (names), `explainSplit`,
 *   `explainRows`, `gridSize`, `kernel`, `bandwidthFactor`,
 *   `categoricalSmoothing`, `className`, `distribution` (boolean), `seed`,
 *   `format`, `dpi`, `width`, `height`. Numbers are input texts.
 * @param {{options?: object, profile?: object}} [context] Result of
 *   `options_json` and the profile of the data.
 * @returns {{configuration: object, errors: {field: string, message: string}[]}}
 *   The mapping and one entry per problem, keyed by form field ("column:<name>"
 *   and "parameter:<name>" for rows of the columns table and model parameters).
 */
export function buildConfiguration(form, context = {}) {
  if (!isPlainObject(form)) throw new TypeError("form must be an object");
  const { options = null, profile = null } = context;
  const configuration = defaultConfiguration(options?.defaults ?? {});
  const errors = [];
  const fail = (field, message) => errors.push({ field, message });

  if (form.source === "upload") {
    configuration.dataset = null;
    if (typeof form.upload?.csvText !== "string" || form.upload.csvText.trim() === "") {
      fail("upload", "Choose a CSV file.");
    }
  } else if (form.source === "bundled") {
    configuration.dataset = form.dataset || null;
    if (!form.dataset) fail("dataset", "Choose a dataset.");
  } else {
    throw new TypeError(`unknown data source: ${form.source}`);
  }

  const target = form.target || null;
  configuration.target = target;
  if (target === null && form.source === "upload") fail("target", "Choose the target column.");
  configuration.task = form.task;

  const columns = form.columns ?? [];
  const cyclic = {};
  for (const column of columns) {
    if (column.name === target || column.drop) continue;
    if (!allowedTypes(column).includes(column.type)) {
      fail(`column:${column.name}`, `Column "${column.name}" holds text, so it can only be categorical.`);
    } else if (column.type === "cyclic") {
      const label = `Period of "${column.name}"`;
      const { value, error } = parseNumberField(column.period, { label });
      if (error) fail(`column:${column.name}`, error);
      else if (value <= 0) fail(`column:${column.name}`, `${label} must be greater than 0.`);
      else cyclic[column.name] = value;
    }
  }
  const kept = columns.filter((column) => column.name !== target && !column.drop);
  if (columns.length > 0 && kept.length === 0) {
    fail("columns", "Keep at least one column besides the target.");
  }
  configuration.features = kept.filter((column) => column.explain).map((column) => column.name);
  configuration.categorical_features = kept
    .filter((column) => column.type === "categorical")
    .map((column) => column.name);
  configuration.cyclic_features = cyclic;
  configuration.drop_columns = columns
    .filter((column) => column.name !== target && column.drop)
    .map((column) => column.name);

  configuration.missing = form.missing;
  for (const [field, key] of NUMBER_FIELDS) {
    const rule = NUMBER_RULES[key];
    const { value, error } = parseNumberField(form[field], {
      label: rule.label,
      integer: rule.integer ?? false,
      optional: rule.nullable ?? false,
    });
    if (error) fail(field, error);
    else configuration[key] = value;
  }
  if (Object.hasOwn(SCALE_CHOICES, form.scaleNumeric)) {
    configuration.scale_numeric = SCALE_CHOICES[form.scaleNumeric];
  } else {
    fail("scaleNumeric", "Scale numeric columns must be auto, yes or no.");
  }

  configuration.model = form.model;
  const overrides = {};
  for (const parameter of form.parameters ?? []) {
    const input = parameter.kind === "boolean" ? parameter.checked : parameter.text;
    const { value, error } = parseParameterValue(input, parameter.kind);
    if (error) fail(`parameter:${parameter.name}`, `${parameter.name} ${error}`);
    else if (!sameValue(value, parameter.defaultValue)) overrides[parameter.name] = value;
  }
  configuration.model_parameters = overrides;

  const problemType = TASKS.includes(form.task) ? effectiveTask(form.task, profile, target) : null;
  const techniques = form.techniques ?? [];
  if (techniques.length === 0) {
    fail("techniques", "Choose at least one technique.");
  } else if (options && problemType) {
    const defaults = defaultTechniques(options, problemType);
    configuration.techniques = sameMembers(techniques, defaults) ? null : [...techniques];
  } else {
    configuration.techniques = [...techniques];
  }

  configuration.explain_split = form.explainSplit;
  configuration.kernel = form.kernel;
  const oneClass = options === null || drawsOneClass(options, techniques);
  configuration.class_name =
    problemType === "classification" && form.className && oneClass ? form.className : null;
  configuration.distribution = Boolean(form.distribution);
  configuration.format = form.format;

  const failed = new Set(errors.map((error) => error.field));
  for (const { key, message } of validateConfiguration(configuration, options)) {
    const field = FIELD_OF_KEY[key] ?? key;
    if (!failed.has(field)) fail(field, message);
  }
  return { configuration, errors };
}

/**
 * Guess whether a target column calls for regression or classification.
 *
 * The profile's own guess for the column (`task`, judged in Python from every
 * value, as a run does) wins. Without it, text columns and numeric columns with
 * at most {@link CLASSIFICATION_MAX_LEVELS} distinct integer values among the
 * examples look like classes.
 *
 * @param {object|null} profile Profile of the data, or null while none is loaded.
 * @param {string|null} target Target column.
 * @returns {"regression"|"classification"|null} The guess, or null without a known target.
 */
export function guessTask(profile, target) {
  if (profile === null || profile === undefined) return null;
  if (!isPlainObject(profile)) throw new TypeError("profile must be an object");
  if (!target) return null;
  if (profile.task && profile.target === target) return profile.task;
  const column = (profile.columns ?? []).find((item) => item.name === target);
  if (!column) return null;
  if (PROBLEM_TYPES.includes(column.task)) return column.task;
  if (column.kind === "categorical") return "classification";
  const integers = (column.examples ?? []).every((example) => INTEGER_TEXT.test(String(example).trim()));
  return integers && column.n_unique <= CLASSIFICATION_MAX_LEVELS ? "classification" : "regression";
}

/**
 * Resolve the task the run will use.
 *
 * @param {string} task "auto", "regression" or "classification".
 * @param {object|null} profile Profile of the data.
 * @param {string|null} target Target column.
 * @returns {"regression"|"classification"} The chosen task, or the guess for "auto"
 *   (regression when there is no guess).
 */
export function effectiveTask(task, profile, target) {
  if (PROBLEM_TYPES.includes(task)) return task;
  if (task !== "auto") throw new RangeError(`unknown task: ${task}`);
  return guessTask(profile, target) ?? "regression";
}

/**
 * Return one editable row per column of a profile.
 *
 * @param {object} profile Result of `profile_dataset_json` or `profile_csv_json`.
 * @returns {object[]} Rows with `name`, `kind`, `nUnique`, `nMissing`, `examples`,
 *   `explain` (false), `type` (the suggested type), `period` (text) and `drop` (false).
 */
export function initialColumns(profile) {
  if (!isPlainObject(profile) || !Array.isArray(profile.columns)) {
    throw new TypeError("profile.columns must be a list");
  }
  return profile.columns.map((column) => {
    const allowed = allowedTypes(column);
    return {
      name: String(column.name),
      kind: column.kind,
      nUnique: column.n_unique ?? null,
      nMissing: column.n_missing ?? 0,
      examples: (column.examples ?? []).map(String),
      explain: false,
      type: allowed.includes(column.suggested_type) ? column.suggested_type : allowed[0],
      period: column.period === null || column.period === undefined ? "" : String(column.period),
      drop: false,
    };
  });
}

/**
 * Return the types a column can take.
 *
 * @param {{kind: string}} column Column with kind "numerical" or "categorical".
 * @returns {string[]} Text columns can only be categorical; numbers can be any type.
 */
export function allowedTypes(column) {
  if (column?.kind === "categorical") return ["categorical"];
  if (column?.kind === "numerical") return [...COLUMN_TYPES];
  throw new TypeError(`unknown column kind: ${column?.kind}`);
}

/**
 * Return a copy of the columns with one row changed.
 *
 * Explaining a column clears its drop mark and dropping it clears its explain mark.
 *
 * @param {object[]} columns Rows from {@link initialColumns}.
 * @param {string} name Column to change.
 * @param {{explain?: boolean, type?: string, period?: string, drop?: boolean}} changes New values.
 * @returns {object[]} A new list; the input is not modified.
 */
export function updateColumn(columns, name, changes) {
  const unknown = Object.keys(changes ?? {}).filter((key) => !COLUMN_CHANGES.has(key));
  if (unknown.length > 0) throw new TypeError(`unknown column fields: ${unknown.join(", ")}`);
  const index = columns.findIndex((column) => column.name === name);
  if (index === -1) throw new RangeError(`unknown column: ${name}`);
  const next = { ...columns[index], ...changes };
  if (!allowedTypes(next).includes(next.type)) {
    throw new RangeError(`column "${name}" cannot be ${next.type}`);
  }
  if (changes.drop === true) next.explain = false;
  if (changes.explain === true) next.drop = false;
  return columns.map((column, position) => (position === index ? next : column));
}

/**
 * Describe a column in one short line.
 *
 * @param {object} column Row from {@link initialColumns}.
 * @returns {string} For example "numerical · 595 unique · e.g. 8.18, 9.08, 1.23".
 */
export function columnSummary(column) {
  if (!isPlainObject(column) || typeof column.kind !== "string") {
    throw new TypeError("column must have a kind");
  }
  const parts = [column.kind];
  if (Number.isFinite(column.nUnique)) parts.push(`${column.nUnique} unique`);
  if (column.nMissing > 0) parts.push(`${column.nMissing} missing`);
  const examples = (column.examples ?? [])
    .slice(0, 3)
    .map((example) => (example.length > 16 ? `${example.slice(0, 15)}…` : example));
  if (examples.length > 0) parts.push(`e.g. ${examples.join(", ")}`);
  return parts.join(" · ");
}

/**
 * Find a model preset in the options.
 *
 * @param {object} options Result of `options_json`.
 * @param {string} name Preset name, for example "random_forest".
 * @returns {object} The preset with `name`, `label` and `parameters`.
 */
export function modelPreset(options, name) {
  const preset = options?.models?.find((item) => item.name === name);
  if (!preset) throw new RangeError(`unknown model preset: ${name}`);
  return preset;
}

/**
 * Describe the parameter inputs of a preset for one task.
 *
 * @param {object} preset Preset from {@link modelPreset}.
 * @param {"regression"|"classification"} problemType Task.
 * @returns {object[]} Fields with `name`, `kind` (see {@link parameterKind}),
 *   `defaultValue`, `text` and `checked`.
 */
export function parameterFields(preset, problemType) {
  if (!PROBLEM_TYPES.includes(problemType)) throw new RangeError(`unknown task: ${problemType}`);
  const defaults = preset?.parameters?.[problemType];
  if (!isPlainObject(defaults)) throw new TypeError(`the preset has no ${problemType} parameters`);
  return Object.entries(defaults).map(([name, value]) => ({
    name,
    kind: parameterKind(value),
    defaultValue: value,
    text: formatValue(value),
    checked: value === true,
  }));
}

/**
 * Classify a default parameter value to choose its input.
 *
 * @param {*} value Default value from the preset.
 * @returns {"null"|"boolean"|"number"|"string"|"list"|"json"} The input kind.
 */
export function parameterKind(value) {
  if (value === undefined) throw new TypeError("a parameter default cannot be undefined");
  if (value === null) return "null";
  if (typeof value === "boolean") return "boolean";
  if (typeof value === "number") return "number";
  if (typeof value === "string") return "string";
  if (Array.isArray(value) && value.length > 0 && value.every((item) => typeof item === "number")) {
    return "list";
  }
  return "json";
}

/**
 * Parse the input of a model parameter.
 *
 * "None" or "null" mean Python None for text and empty-default parameters.
 *
 * @param {string|boolean} input Input text, or the checkbox state for booleans.
 * @param {string} kind Kind from {@link parameterKind}.
 * @returns {{value: *, error: (string|null)}} The value, or an error message to
 *   show after the parameter name.
 */
export function parseParameterValue(input, kind) {
  const ok = (value) => ({ value, error: null });
  const bad = (error) => ({ value: null, error });
  const text = typeof input === "boolean" ? String(input) : String(input ?? "").trim();
  const lower = text.toLowerCase();
  switch (kind) {
    case "boolean":
      if (lower === "true" || lower === "false") return ok(lower === "true");
      return bad("must be true or false.");
    case "number":
      return DECIMAL.test(text) && Number.isFinite(Number(text)) ? ok(Number(text)) : bad("must be a number.");
    case "string":
      if (text === "") return bad("must not be empty.");
      return ok(NONE_WORDS.has(lower) ? null : text);
    case "null":
      if (text === "" || NONE_WORDS.has(lower)) return ok(null);
      if (DECIMAL.test(text) && Number.isFinite(Number(text))) return ok(Number(text));
      if (lower === "true" || lower === "false") return ok(lower === "true");
      return ok(text);
    case "list": {
      const parts = text.replace(/^[[(]\s*|\s*[\])]$/g, "").split(/[\s,]+/).filter(Boolean);
      if (parts.length === 0) return bad("must list at least one number.");
      if (!parts.every((part) => DECIMAL.test(part))) return bad("must be numbers separated by commas.");
      return ok(parts.map(Number));
    }
    case "json":
      try {
        return ok(JSON.parse(text));
      } catch {
        return bad("must be valid JSON.");
      }
    default:
      throw new TypeError(`unknown parameter kind: ${kind}`);
  }
}

/**
 * Return the techniques offered for a task.
 *
 * @param {object} options Result of `options_json`.
 * @param {"regression"|"classification"} problemType Task.
 * @returns {{name: string, label: string, default: boolean}[]} The techniques.
 */
export function techniquesForTask(options, problemType) {
  const list = options?.techniques?.[problemType];
  if (!Array.isArray(list)) throw new RangeError(`no techniques for task: ${problemType}`);
  return list;
}

/**
 * Return the names of the techniques a task uses by default.
 *
 * @param {object} options Result of `options_json`.
 * @param {"regression"|"classification"} problemType Task.
 * @returns {string[]} Names marked `default`.
 */
export function defaultTechniques(options, problemType) {
  return techniquesForTask(options, problemType)
    .filter((item) => item.default)
    .map((item) => item.name);
}

/**
 * Return the class names offered in the class select.
 *
 * Both sources name the classes as the run does (for example "setosa", not
 * the code "0"), in the model's order, so the first one is the class drawn
 * when none is chosen.
 *
 * @param {object|null} profile Profile of the data.
 * @param {string|null} target Target column.
 * @param {string[]} [classNames] Classes reported by the last run on this target.
 * @returns {string[]} The reported classes, else the `class_labels` of the
 *   target in the profile, else an empty list.
 */
export function classChoices(profile, target, classNames = []) {
  if (!Array.isArray(classNames)) throw new TypeError("classNames must be a list");
  if (classNames.length > 0) return uniqueStrings(classNames);
  const column = profile?.columns?.find((item) => item.name === target);
  return Array.isArray(column?.class_labels) ? uniqueStrings(column.class_labels) : [];
}

/**
 * Return whether a technique that draws a single class is among the given ones.
 *
 * @param {object} options Result of `options_json`.
 * @param {string[]} techniques Technique names.
 * @returns {boolean} True when one of them is marked `one_class`.
 */
export function drawsOneClass(options, techniques) {
  if (!Array.isArray(techniques)) throw new TypeError("techniques must be a list");
  const oneClass = techniquesForTask(options, "classification")
    .filter((item) => item.one_class)
    .map((item) => item.name);
  return techniques.some((name) => oneClass.includes(name));
}

/**
 * Describe the class select: its empty option, its hint and whether it applies.
 *
 * Only the techniques of one class draw the chosen class; stacked techniques
 * always draw every class.
 *
 * @param {string[]} choices Classes offered, from {@link classChoices}.
 * @param {string[]} techniques Names of the ticked techniques.
 * @param {object} options Result of `options_json`.
 * @returns {{emptyLabel: string, hint: string, disabled: boolean}} Text of the
 *   empty option ("Default class", with its name when known: the second of
 *   two classes, the first otherwise, as in fgx), the hint, and
 *   whether the select is disabled (no technique of one class is ticked).
 */
export function classSelect(choices, techniques, options) {
  if (!Array.isArray(choices)) throw new TypeError("choices must be a list");
  const drawn = choices.length === 2 ? choices[1] : choices[0];
  const emptyLabel = choices.length > 0 ? `Default class (${drawn})` : "Default class";
  const disabled = !drawsOneClass(options, techniques);
  const use = disabled
    ? "Only the techniques of one class draw a single class: tick one to choose it."
    : "Only the techniques of one class draw it.";
  const list = choices.length > 0 ? "" : " Run once to list the classes.";
  return { emptyLabel, disabled, hint: `${use} Stacked techniques always draw every class.${list}` };
}

/**
 * Decode an uploaded file as UTF-8 text, as `read_table` does.
 *
 * @param {ArrayBuffer|ArrayBufferView} bytes The file content.
 * @param {string} filename The file name, for the message.
 * @returns {string} The text, without a byte order mark.
 * @throws {FgxError} A "ValueError" when the content is not UTF-8.
 */
export function decodeUpload(bytes, filename) {
  if (!(bytes instanceof ArrayBuffer) && !ArrayBuffer.isView(bytes)) {
    throw new TypeError("bytes must be an ArrayBuffer or a typed array");
  }
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    throw new FgxError("ValueError", `${filename} is not UTF-8 text; save it as CSV with UTF-8`);
  }
}

/**
 * Check a file chosen for upload before reading it.
 *
 * @param {{name: string, size: number}} file The chosen file.
 * @returns {string|null} A message for the user, or null when the file can be read.
 */
export function checkUpload(file) {
  if (typeof file?.name !== "string" || typeof file?.size !== "number") {
    throw new TypeError("file must have a name and a size");
  }
  if (!/\.(csv|txt)$/i.test(file.name)) return "Choose a CSV file (.csv or .txt).";
  if (file.size === 0) return "The file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) {
    return `The file is larger than ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB. Upload a smaller sample.`;
  }
  return null;
}

/**
 * Decode base64 text into bytes.
 *
 * @param {string} text Base64 text; whitespace is ignored.
 * @returns {Uint8Array} The decoded bytes.
 */
export function base64ToBytes(text) {
  if (typeof text !== "string") throw new TypeError("base64 data must be text");
  let binary;
  try {
    binary = atob(text.replace(/\s+/g, ""));
  } catch {
    throw new FgxError("FigureError", "The figure data is not valid base64.");
  }
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

/**
 * Return the figure of a run result as a Blob.
 *
 * @param {object} result Result of `run_json`.
 * @returns {Blob} The PNG or SVG image.
 */
export function figureBlob(result) {
  const mediaType = result?.media_type;
  if (!Object.values(MEDIA_TYPES).includes(mediaType)) {
    throw new FgxError("FigureError", `Unsupported figure type "${mediaType}".`);
  }
  const bytes = base64ToBytes(result.image_base64);
  if (bytes.length === 0) throw new FgxError("FigureError", "The figure is empty.");
  return new Blob([bytes], { type: mediaType });
}

/**
 * Create an object URL for the figure of a run result.
 *
 * Release it with `URL.revokeObjectURL` when the figure is replaced.
 *
 * @param {object} result Result of `run_json`.
 * @param {{createObjectURL: function(Blob): string}} [urlApi] Object URL factory.
 * @returns {string} The object URL.
 */
export function createFigureUrl(result, urlApi = URL) {
  return urlApi.createObjectURL(figureBlob(result));
}

/**
 * Turn text into a short file-name-safe slug.
 *
 * @param {*} text Any text.
 * @param {string} [fallback] Slug used when nothing is left.
 * @returns {string} Lowercase letters, digits and dashes, at most 40 characters.
 */
export function slugify(text, fallback = "data") {
  const slug = String(text ?? "")
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 40)
    .replace(/-+$/, "");
  return slug || fallback;
}

/**
 * Return the download file name of a figure.
 *
 * @param {object} result Result of `run_json`.
 * @param {string} sourceName Dataset name or uploaded file name.
 * @returns {string} For example "fgx-bike-sharing-cnt-random-forest.png".
 */
export function downloadName(result, sourceName) {
  if (!FORMATS.includes(result?.format)) throw new RangeError(`unknown figure format: ${result?.format}`);
  const stem = String(sourceName ?? "").replace(/\.[^.]*$/, "");
  const parts = ["fgx", slugify(stem), slugify(result.target, "target"), slugify(result.model, "model")];
  return `${parts.join("-")}.${result.format}`;
}

/**
 * Describe the test score of a run.
 *
 * @param {object} result Result of `run_json`.
 * @returns {string} For example "R² = 0.874", or a note when there are no test rows.
 */
export function formatScore(result) {
  const names = { R2: "R²", accuracy: "Accuracy" };
  const name = names[result?.metric_name];
  if (name === undefined) throw new RangeError(`unknown metric: ${result?.metric_name}`);
  if (typeof result.test_score !== "number" || !Number.isFinite(result.test_score)) {
    return `${name} not available (no test rows)`;
  }
  return `${name} = ${result.test_score.toFixed(3)}`;
}

/**
 * Format a duration.
 *
 * @param {number} seconds Duration in seconds.
 * @returns {string} "3.2 s", "42 s" or "2 min 5 s".
 */
export function formatSeconds(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
    throw new RangeError("seconds must be a non-negative number");
  }
  if (seconds < 10) return `${seconds.toFixed(1)} s`;
  const total = Math.round(seconds);
  if (total < 60) return `${total} s`;
  return `${Math.floor(total / 60)} min ${total % 60} s`;
}

/**
 * Return the label and value pairs shown under the figure.
 *
 * @param {object} result Result of `run_json`.
 * @param {object|null} [options] Result of `options_json`, for the model label.
 * @returns {string[][]} Pairs such as ["Test score", "R² = 0.874"].
 */
export function resultSummary(result, options = null) {
  if (!isPlainObject(result)) throw new TypeError("result must be an object");
  const model = options?.models?.find((item) => item.name === result.model)?.label ?? result.model;
  return [
    ["Model", `${model} (${result.problem_type})`],
    ["Test score", formatScore(result)],
    ["Rows", `${result.n_rows} used: ${result.n_train} to train, ${result.n_test} to test`],
    ["Explained", (result.features ?? []).join(", ")],
    ["Time", formatSeconds(result.elapsed_seconds)],
  ];
}

function pythonMessage(message, type) {
  const text = String(message ?? "").trim();
  if (!text.includes("Traceback (most recent call last)")) return text;
  const lines = text.split("\n").map((line) => line.trim()).filter(Boolean);
  const last = lines[lines.length - 1];
  return last.startsWith(`${type}: `) ? last.slice(type.length + 2) : last;
}

/**
 * Turn anything thrown or reported into a readable error.
 *
 * Python tracebacks are reduced to their last line.
 *
 * @param {*} error An Error, a {type, message} object or a string.
 * @returns {{type: string, message: string}} Type name and message, never empty.
 */
export function describeError(error) {
  const fallback = "Something went wrong.";
  if (error instanceof Error) {
    const type = typeof error.type === "string" && error.type !== "" ? error.type : error.name || "Error";
    return { type, message: pythonMessage(error.message, type) || fallback };
  }
  if (isPlainObject(error) && typeof error.message === "string") {
    const type = typeof error.type === "string" && error.type !== "" ? error.type : "Error";
    return { type, message: error.message.trim() || fallback };
  }
  if (typeof error === "string" && error.trim() !== "") return { type: "Error", message: error.trim() };
  return { type: "Error", message: fallback };
}

/**
 * Parse the JSON text returned by a `json_api` function.
 *
 * @param {string} text Returned text.
 * @returns {{ok: true, result: *}|{ok: false, error: {type: string, message: string}}}
 *   The envelope; malformed text becomes a "ProtocolError".
 */
export function parseEnvelope(text) {
  const protocolError = (message) => ({ ok: false, error: { type: "ProtocolError", message } });
  if (typeof text !== "string") return protocolError("fgx returned no answer.");
  let value;
  try {
    value = JSON.parse(text);
  } catch {
    return protocolError("fgx returned an answer that is not JSON.");
  }
  if (!isPlainObject(value) || typeof value.ok !== "boolean") {
    return protocolError('fgx returned an answer without an "ok" field.');
  }
  if (value.ok) return { ok: true, result: value.result ?? null };
  const error = isPlainObject(value.error) ? value.error : {};
  return {
    ok: false,
    error: {
      type: typeof error.type === "string" && error.type !== "" ? error.type : "Error",
      message:
        typeof error.message === "string" && error.message !== ""
          ? error.message
          : "fgx reported an error without a message.",
    },
  };
}

/**
 * Resolve the URL of the fgx wheel named in wheels/manifest.json.
 *
 * @param {{wheel: string}} manifest Parsed manifest.
 * @param {string} baseUrl URL of the wheels folder, ending with "/".
 * @returns {string} Absolute URL of the wheel.
 */
export function wheelUrl(manifest, baseUrl) {
  const wheel = manifest?.wheel;
  if (typeof wheel !== "string" || !WHEEL_NAME.test(wheel)) {
    throw new FgxError(
      "SetupError",
      'wheels/manifest.json must name the fgx wheel, for example {"wheel": "fgx-1.0.0-py3-none-any.whl"}.',
    );
  }
  return new URL(wheel, baseUrl).href;
}
