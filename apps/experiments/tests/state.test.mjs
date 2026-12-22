import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  DEFAULT_CONFIGURATION,
  FgxError,
  MAX_UPLOAD_BYTES,
  allowedTypes,
  base64ToBytes,
  buildConfiguration,
  checkUpload,
  classChoices,
  classSelect,
  columnSummary,
  createFigureUrl,
  decodeUpload,
  defaultConfiguration,
  defaultTechniques,
  describeError,
  downloadName,
  drawsOneClass,
  effectiveTask,
  figureBlob,
  formatScore,
  formatSeconds,
  formatValue,
  guessTask,
  initialColumns,
  modelPreset,
  parameterFields,
  parameterKind,
  parseEnvelope,
  parseNumberField,
  parseParameterValue,
  resultSummary,
  slugify,
  techniquesForTask,
  updateColumn,
  validateConfiguration,
  wheelUrl,
} from "../js/state.mjs";
import { bikeForm, bikeProfile, options, runResult, uploadProfile } from "./fixtures.mjs";

function uploadForm(overrides = {}) {
  return {
    ...bikeForm(initialColumns(uploadProfile())),
    source: "upload",
    dataset: "",
    upload: { filename: "shapes.csv", csvText: "size,color,label\n1.5,red,1\n" },
    target: "label",
    ...overrides,
  };
}

describe("FgxError", () => {
  it("keeps the type and the message", () => {
    const error = new FgxError("ValueError", "bad value");
    assert.equal(error.type, "ValueError");
    assert.equal(error.message, "bad value");
  });

  it("is an Error named FgxError", () => {
    const error = new FgxError("SetupError", "missing wheel");
    assert.ok(error instanceof Error);
    assert.equal(error.name, "FgxError");
  });

  it("accepts an empty message", () => {
    assert.equal(new FgxError("Stopped", "").message, "");
  });

  it("can be thrown and caught by type", () => {
    assert.throws(() => {
      throw new FgxError("WorkerError", "stopped");
    }, (error) => error instanceof FgxError && error.type === "WorkerError");
  });
});

describe("defaultConfiguration", () => {
  it("returns every default", () => {
    assert.deepEqual(defaultConfiguration(), structuredClone(DEFAULT_CONFIGURATION));
  });

  it("applies the given defaults", () => {
    const configuration = defaultConfiguration({ grid_size: 80, kernel: "uniform" });
    assert.equal(configuration.grid_size, 80);
    assert.equal(configuration.kernel, "uniform");
    assert.equal(configuration.dpi, 110);
  });

  it("returns an independent copy and ignores unknown keys", () => {
    const configuration = defaultConfiguration({ unknown: 1 });
    configuration.features.push("temp");
    configuration.cyclic_features.mnth = 12;
    assert.equal(Object.hasOwn(configuration, "unknown"), false);
    assert.deepEqual(DEFAULT_CONFIGURATION.features, []);
    assert.deepEqual(defaultConfiguration().cyclic_features, {});
  });

  it("rejects defaults that are not an object", () => {
    assert.throws(() => defaultConfiguration([]), TypeError);
    assert.throws(() => defaultConfiguration(null), TypeError);
  });
});

describe("formatValue", () => {
  it("shows numbers, booleans and text as text", () => {
    assert.equal(formatValue(0.3), "0.3");
    assert.equal(formatValue(true), "true");
    assert.equal(formatValue("auto"), "auto");
  });

  it("joins a list of numbers with commas", () => {
    assert.equal(formatValue([64, 32]), "64, 32");
  });

  it("shows null and undefined as empty text", () => {
    assert.equal(formatValue(null), "");
    assert.equal(formatValue(undefined), "");
  });

  it("writes other objects as JSON and fails on cycles", () => {
    assert.equal(formatValue({ a: [1, "b"] }), '{"a":[1,"b"]}');
    const cycle = {};
    cycle.self = cycle;
    assert.throws(() => formatValue(cycle), TypeError);
  });
});

describe("parseNumberField", () => {
  it("parses whole numbers", () => {
    assert.deepEqual(parseNumberField(" 42 ", { label: "Seed", integer: true }), { value: 42, error: null });
  });

  it("parses decimals and exponents", () => {
    assert.deepEqual(parseNumberField("0.25", { label: "Test size" }), { value: 0.25, error: null });
    assert.deepEqual(parseNumberField("1e-3", { label: "Factor" }), { value: 0.001, error: null });
  });

  it("treats empty text as null only when optional", () => {
    assert.deepEqual(parseNumberField("", { label: "Max rows", optional: true }), { value: null, error: null });
    assert.deepEqual(parseNumberField("  ", { label: "Seed" }), { value: null, error: "Seed is required." });
  });

  it("reports text, fractions and overflow, and needs a label", () => {
    assert.equal(parseNumberField("abc", { label: "DPI" }).error, "DPI must be a number.");
    assert.equal(parseNumberField("1.5", { label: "DPI", integer: true }).error, "DPI must be a whole number.");
    assert.equal(parseNumberField("1e400", { label: "DPI" }).error, "DPI must be a finite number.");
    assert.equal(parseNumberField("0x10", { label: "DPI" }).error, "DPI must be a number.");
    assert.throws(() => parseNumberField("1", {}), TypeError);
  });
});

describe("validateConfiguration", () => {
  it("accepts the defaults", () => {
    assert.deepEqual(validateConfiguration(defaultConfiguration()), []);
  });

  it("accepts a full configuration checked against the options", () => {
    const configuration = {
      ...defaultConfiguration(),
      dataset: "penguins",
      task: "classification",
      features: ["bill_length_mm"],
      categorical_features: ["island"],
      cyclic_features: { day: 7 },
      techniques: ["pdp", "m_pdp"],
      class_name: "Adelie",
      model: "mlp",
      max_rows: null,
      width: 12.5,
    };
    assert.deepEqual(validateConfiguration(configuration, options()), []);
  });

  it("needs train or all rows when there are no test rows", () => {
    const errors = validateConfiguration({ test_size: 0, explain_split: "test" });
    assert.deepEqual(errors.map((error) => error.key), ["explain_split"]);
    assert.deepEqual(validateConfiguration({ test_size: 0, explain_split: "all" }), []);
  });

  it("reports every invalid value and rejects non-objects", () => {
    const errors = validateConfiguration(
      {
        dataset: "nope",
        extra: true,
        grid_size: 1,
        kernel: "box",
        test_size: 1,
        seed: -1,
        features: ["temp"],
        drop_columns: ["temp"],
        categorical_features: ["mnth"],
        cyclic_features: { mnth: 0 },
        techniques: ["shap"],
        task: "regression",
        class_name: "A",
        format: "gif",
      },
      options(),
    );
    const keys = errors.map((error) => error.key);
    for (const key of [
      "extra",
      "dataset",
      "grid_size",
      "kernel",
      "test_size",
      "seed",
      "features",
      "categorical_features",
      "cyclic_features",
      "techniques",
      "class_name",
      "format",
    ]) {
      assert.ok(keys.includes(key), `missing error for ${key}`);
    }
    assert.ok(errors.some((error) => error.message === "Grid size must be between 2 and 500."));
    assert.ok(errors.some((error) => error.message === "Test size must be at least 0 and less than 1."));
    assert.throws(() => validateConfiguration(null), TypeError);
  });
});

describe("buildConfiguration", () => {
  it("builds the default bundled configuration", () => {
    const profile = bikeProfile();
    const { configuration, errors } = buildConfiguration(bikeForm(initialColumns(profile)), {
      options: options(),
      profile,
    });
    assert.deepEqual(errors, []);
    assert.equal(configuration.dataset, "bike_sharing");
    assert.equal(configuration.target, "cnt");
    assert.deepEqual(configuration.features, []);
    assert.deepEqual(configuration.categorical_features, ["season"]);
    assert.deepEqual(configuration.cyclic_features, { mnth: 12 });
    assert.deepEqual(configuration.drop_columns, []);
    assert.equal(configuration.techniques, null);
    assert.deepEqual(configuration.model_parameters, {});
    assert.equal(configuration.scale_numeric, null);
    assert.equal(configuration.max_rows, 2000);
    assert.equal(configuration.class_name, null);
  });

  it("builds an upload configuration with the user's choices", () => {
    let columns = initialColumns(uploadProfile());
    columns = updateColumn(columns, "size", { explain: true });
    columns = updateColumn(columns, "color", { drop: true });
    const form = uploadForm({
      columns,
      task: "classification",
      techniques: ["pdp", "m_pdp"],
      className: "1",
      scaleNumeric: "no",
      maxRows: "",
      width: "9",
      model: "mlp",
      parameters: [
        { name: "hidden_layer_sizes", kind: "list", defaultValue: [64, 32], text: "32, 16", checked: false },
        { name: "alpha", kind: "number", defaultValue: 1, text: "1", checked: false },
      ],
    });
    const { configuration, errors } = buildConfiguration(form, { options: options(), profile: uploadProfile() });
    assert.deepEqual(errors, []);
    assert.equal(configuration.dataset, null);
    assert.equal(configuration.target, "label");
    assert.deepEqual(configuration.features, ["size"]);
    assert.deepEqual(configuration.drop_columns, ["color"]);
    assert.deepEqual(configuration.categorical_features, []);
    assert.deepEqual(configuration.techniques, ["pdp", "m_pdp"]);
    assert.equal(configuration.class_name, "1");
    assert.equal(configuration.scale_numeric, false);
    assert.equal(configuration.max_rows, null);
    assert.equal(configuration.width, 9);
    assert.deepEqual(configuration.model_parameters, { hidden_layer_sizes: [32, 16] });
  });

  it("drops the class when no technique of one class is ticked", () => {
    const form = uploadForm({ task: "classification", techniques: ["pdp", "l_pdp"], className: "1" });
    const built = buildConfiguration(form, { options: options(), profile: uploadProfile() });
    assert.deepEqual(built.errors, []);
    assert.equal(built.configuration.class_name, null);
    const withoutOptions = buildConfiguration(form, { profile: uploadProfile() });
    assert.equal(withoutOptions.configuration.class_name, "1");
  });

  it("skips the target, keeps default techniques as null and needs one kept column", () => {
    const profile = bikeProfile();
    let columns = updateColumn(initialColumns(profile), "cnt", { explain: true });
    const form = { ...bikeForm(columns), techniques: ["l_pdp", "pdp"], className: "ignored" };
    const built = buildConfiguration(form, { options: options(), profile });
    assert.deepEqual(built.configuration.features, []);
    assert.equal(built.configuration.techniques, null);
    assert.equal(built.configuration.class_name, null);

    for (const name of ["season", "mnth", "temp", "hum"]) columns = updateColumn(columns, name, { drop: true });
    const dropped = buildConfiguration(bikeForm(columns), { options: options(), profile });
    assert.deepEqual(dropped.errors, [{ field: "columns", message: "Keep at least one column besides the target." }]);
  });

  it("reports invalid inputs by field and rejects unknown sources", () => {
    const profile = bikeProfile();
    const columns = updateColumn(initialColumns(profile), "mnth", { period: "-3" });
    const form = {
      ...bikeForm(columns),
      gridSize: "many",
      testSize: "0",
      seed: "1.5",
      techniques: [],
      scaleNumeric: "maybe",
      parameters: [{ name: "n_estimators", kind: "number", defaultValue: 100, text: "lots", checked: false }],
    };
    const { configuration, errors } = buildConfiguration(form, { options: options(), profile });
    const fields = errors.map((error) => error.field);
    assert.deepEqual(fields.sort(), [
      "column:mnth",
      "explainSplit",
      "gridSize",
      "parameter:n_estimators",
      "scaleNumeric",
      "seed",
      "techniques",
    ]);
    assert.equal(configuration.grid_size, 50);
    assert.ok(errors.some((error) => error.message === "n_estimators must be a number."));

    const missing = buildConfiguration(uploadForm({ upload: null, target: "" }), { options: options() });
    assert.deepEqual(missing.errors.map((error) => error.field).sort(), ["target", "upload"]);
    assert.throws(() => buildConfiguration({ ...bikeForm([]), source: "url" }), TypeError);
    assert.throws(() => buildConfiguration(null), TypeError);
  });
});

describe("guessTask", () => {
  it("uses the dataset task for the dataset target", () => {
    assert.equal(guessTask(bikeProfile(), "cnt"), "regression");
  });

  it("reads classes from text and from few integer values", () => {
    const profile = uploadProfile();
    assert.equal(guessTask(profile, "color"), "classification");
    assert.equal(guessTask(profile, "label"), "classification");
    assert.equal(guessTask(profile, "size"), "regression");
    assert.equal(guessTask(bikeProfile(), "temp"), "regression");
  });

  it("trusts the column task of the profile over the examples", () => {
    const column = { name: "score", kind: "numerical", n_unique: 6, examples: ["1", "2", "3", "4", "5"] };
    const profile = { columns: [{ ...column, task: "regression" }] };
    assert.equal(guessTask(profile, "score"), "regression");
    assert.equal(guessTask({ columns: [column] }, "score"), "classification");
  });

  it("returns null without a profile, a target or a known column", () => {
    assert.equal(guessTask(null, "cnt"), null);
    assert.equal(guessTask(bikeProfile(), ""), null);
    assert.equal(guessTask(bikeProfile(), "missing"), null);
  });

  it("rejects a profile that is not an object", () => {
    assert.throws(() => guessTask("profile", "cnt"), TypeError);
  });
});

describe("effectiveTask", () => {
  it("keeps an explicit task", () => {
    assert.equal(effectiveTask("classification", bikeProfile(), "cnt"), "classification");
  });

  it("resolves auto from the target", () => {
    assert.equal(effectiveTask("auto", uploadProfile(), "color"), "classification");
  });

  it("falls back to regression when auto has no guess", () => {
    assert.equal(effectiveTask("auto", null, null), "regression");
  });

  it("rejects unknown tasks", () => {
    assert.throws(() => effectiveTask("clustering", bikeProfile(), "cnt"), RangeError);
  });
});

describe("initialColumns", () => {
  it("creates one unticked row per column", () => {
    const rows = initialColumns(bikeProfile());
    assert.deepEqual(rows.map((row) => row.name), ["season", "mnth", "temp", "hum", "cnt"]);
    assert.ok(rows.every((row) => row.explain === false && row.drop === false));
    assert.deepEqual(rows[2], {
      name: "temp",
      kind: "numerical",
      nUnique: 498,
      nMissing: 2,
      examples: ["8.18", "9.08", "1.23", "1.6", "5.3"],
      explain: false,
      type: "numerical",
      period: "",
      drop: false,
    });
  });

  it("keeps the suggested type and period", () => {
    const mnth = initialColumns(bikeProfile())[1];
    assert.equal(mnth.type, "cyclic");
    assert.equal(mnth.period, "12");
  });

  it("falls back to an allowed type and accepts no columns", () => {
    const profile = { columns: [{ name: "city", kind: "categorical", suggested_type: "numerical" }] };
    assert.equal(initialColumns(profile)[0].type, "categorical");
    assert.deepEqual(initialColumns({ columns: [] }), []);
  });

  it("rejects profiles without columns or with unknown kinds", () => {
    assert.throws(() => initialColumns({}), TypeError);
    assert.throws(() => initialColumns({ columns: [{ name: "x", kind: "date" }] }), TypeError);
  });
});

describe("allowedTypes", () => {
  it("offers every type for numbers", () => {
    assert.deepEqual(allowedTypes({ kind: "numerical" }), ["numerical", "categorical", "cyclic"]);
  });

  it("offers only categorical for text", () => {
    assert.deepEqual(allowedTypes({ kind: "categorical" }), ["categorical"]);
  });

  it("returns a new list each time", () => {
    allowedTypes({ kind: "numerical" }).pop();
    assert.equal(allowedTypes({ kind: "numerical" }).length, 3);
  });

  it("rejects unknown kinds", () => {
    assert.throws(() => allowedTypes({ kind: "date" }), TypeError);
    assert.throws(() => allowedTypes(null), TypeError);
  });
});

describe("updateColumn", () => {
  it("ticks a column to explain", () => {
    const rows = updateColumn(initialColumns(bikeProfile()), "temp", { explain: true });
    assert.equal(rows[2].explain, true);
  });

  it("makes a column cyclic with a period", () => {
    const rows = updateColumn(initialColumns(bikeProfile()), "hum", { type: "cyclic", period: "100" });
    assert.equal(rows[3].type, "cyclic");
    assert.equal(rows[3].period, "100");
  });

  it("keeps explain and drop exclusive without changing the input", () => {
    const original = initialColumns(bikeProfile());
    const explained = updateColumn(original, "temp", { explain: true });
    const dropped = updateColumn(explained, "temp", { drop: true });
    assert.equal(dropped[2].explain, false);
    assert.equal(updateColumn(dropped, "temp", { explain: true })[2].drop, false);
    assert.equal(original[2].explain, false);
  });

  it("rejects unknown columns, fields and types", () => {
    const rows = initialColumns(bikeProfile());
    assert.throws(() => updateColumn(rows, "nope", { explain: true }), RangeError);
    assert.throws(() => updateColumn(rows, "season", { type: "numerical" }), RangeError);
    assert.throws(() => updateColumn(rows, "temp", { name: "t" }), TypeError);
  });
});

describe("columnSummary", () => {
  it("describes a numeric column with missing values", () => {
    const temp = initialColumns(bikeProfile())[2];
    assert.equal(columnSummary(temp), "numerical · 498 unique · 2 missing · e.g. 8.18, 9.08, 1.23");
  });

  it("describes a text column", () => {
    const season = initialColumns(bikeProfile())[0];
    assert.equal(columnSummary(season), "categorical · 4 unique · e.g. WINTER, SPRING, SUMMER");
  });

  it("shortens long examples and skips what is unknown", () => {
    const column = { kind: "categorical", nUnique: null, nMissing: 0, examples: ["a very long example text"] };
    assert.equal(columnSummary(column), "categorical · e.g. a very long exa…");
    assert.equal(columnSummary({ kind: "numerical" }), "numerical");
  });

  it("rejects a column without a kind", () => {
    assert.throws(() => columnSummary({ name: "x" }), TypeError);
  });
});

describe("modelPreset", () => {
  it("finds the random forest", () => {
    assert.equal(modelPreset(options(), "random_forest").label, "Random forest");
  });

  it("finds the MLP", () => {
    assert.deepEqual(modelPreset(options(), "mlp").parameters.regression.hidden_layer_sizes, [64, 32]);
  });

  it("returns the preset object itself", () => {
    const opts = options();
    assert.equal(modelPreset(opts, "linear"), opts.models[2]);
  });

  it("rejects unknown presets and missing options", () => {
    assert.throws(() => modelPreset(options(), "svm"), RangeError);
    assert.throws(() => modelPreset(null, "mlp"), RangeError);
  });
});

describe("parameterFields", () => {
  it("lists the random forest regression parameters", () => {
    assert.deepEqual(parameterFields(modelPreset(options(), "random_forest"), "regression"), [
      { name: "n_estimators", kind: "number", defaultValue: 100, text: "100", checked: false },
    ]);
  });

  it("follows the task and the value kinds", () => {
    const linear = parameterFields(modelPreset(options(), "linear"), "classification");
    assert.deepEqual(linear.map((field) => field.name), ["max_iter"]);
    const mlp = parameterFields(modelPreset(options(), "mlp"), "regression");
    assert.equal(mlp[0].kind, "list");
    assert.equal(mlp[0].text, "64, 32");
  });

  it("returns no fields for a preset without parameters", () => {
    const preset = { name: "x", parameters: { regression: {}, classification: {} } };
    assert.deepEqual(parameterFields(preset, "regression"), []);
  });

  it("rejects unknown tasks and missing parameters", () => {
    assert.throws(() => parameterFields(modelPreset(options(), "mlp"), "auto"), RangeError);
    assert.throws(() => parameterFields({ parameters: {} }, "regression"), TypeError);
  });
});

describe("parameterKind", () => {
  it("recognises numbers and text", () => {
    assert.equal(parameterKind(0.1), "number");
    assert.equal(parameterKind("auto"), "string");
  });

  it("recognises booleans and null", () => {
    assert.equal(parameterKind(false), "boolean");
    assert.equal(parameterKind(null), "null");
  });

  it("uses json for empty, mixed or nested values", () => {
    assert.equal(parameterKind([64, 32]), "list");
    assert.equal(parameterKind([]), "json");
    assert.equal(parameterKind([1, "a"]), "json");
    assert.equal(parameterKind({ a: 1 }), "json");
  });

  it("rejects undefined", () => {
    assert.throws(() => parameterKind(undefined), TypeError);
  });
});

describe("parseParameterValue", () => {
  it("parses numbers and booleans", () => {
    assert.deepEqual(parseParameterValue(" 0.05 ", "number"), { value: 0.05, error: null });
    assert.deepEqual(parseParameterValue(true, "boolean"), { value: true, error: null });
    assert.deepEqual(parseParameterValue("False", "boolean"), { value: false, error: null });
  });

  it("parses lists, text and JSON", () => {
    assert.deepEqual(parseParameterValue("(128, 64 32)", "list"), { value: [128, 64, 32], error: null });
    assert.deepEqual(parseParameterValue("[10]", "list"), { value: [10], error: null });
    assert.deepEqual(parseParameterValue("sqrt", "string"), { value: "sqrt", error: null });
    assert.deepEqual(parseParameterValue('{"a": 1}', "json"), { value: { a: 1 }, error: null });
  });

  it("reads None and empty defaults", () => {
    assert.deepEqual(parseParameterValue("None", "string"), { value: null, error: null });
    assert.deepEqual(parseParameterValue("", "null"), { value: null, error: null });
    assert.deepEqual(parseParameterValue("8", "null"), { value: 8, error: null });
    assert.deepEqual(parseParameterValue("true", "null"), { value: true, error: null });
    assert.deepEqual(parseParameterValue("log2", "null"), { value: "log2", error: null });
  });

  it("reports invalid input and rejects unknown kinds", () => {
    assert.equal(parseParameterValue("ten", "number").error, "must be a number.");
    assert.equal(parseParameterValue("yes", "boolean").error, "must be true or false.");
    assert.equal(parseParameterValue("", "string").error, "must not be empty.");
    assert.equal(parseParameterValue("", "list").error, "must list at least one number.");
    assert.equal(parseParameterValue("64, x", "list").error, "must be numbers separated by commas.");
    assert.equal(parseParameterValue("{", "json").error, "must be valid JSON.");
    assert.throws(() => parseParameterValue("1", "date"), TypeError);
  });
});

describe("techniquesForTask", () => {
  it("lists the regression techniques", () => {
    assert.deepEqual(techniquesForTask(options(), "regression").map((item) => item.name), ["pdp", "ice", "l_pdp"]);
  });

  it("lists the classification techniques", () => {
    assert.deepEqual(techniquesForTask(options(), "classification").map((item) => item.label), [
      "PDP",
      "l-PDP",
      "m-PDP",
    ]);
  });

  it("accepts an empty list", () => {
    assert.deepEqual(techniquesForTask({ techniques: { regression: [] } }, "regression"), []);
  });

  it("rejects tasks without techniques", () => {
    assert.throws(() => techniquesForTask(options(), "auto"), RangeError);
    assert.throws(() => techniquesForTask(null, "regression"), RangeError);
  });
});

describe("defaultTechniques", () => {
  it("returns the regression defaults", () => {
    assert.deepEqual(defaultTechniques(options(), "regression"), ["pdp", "l_pdp"]);
  });

  it("returns the classification defaults", () => {
    assert.deepEqual(defaultTechniques(options(), "classification"), ["pdp", "l_pdp"]);
  });

  it("returns an empty list when nothing is a default", () => {
    const opts = { techniques: { regression: [{ name: "ice", label: "ICE", default: false }] } };
    assert.deepEqual(defaultTechniques(opts, "regression"), []);
  });

  it("rejects unknown tasks", () => {
    assert.throws(() => defaultTechniques(options(), "ranking"), RangeError);
  });
});

describe("classChoices", () => {
  it("prefers the classes reported by a run", () => {
    assert.deepEqual(classChoices(uploadProfile(), "label", ["b", "a", "b"]), ["b", "a"]);
  });

  it("uses the class labels of the profile", () => {
    assert.deepEqual(classChoices(uploadProfile(), "label"), ["0", "1"]);
    assert.deepEqual(classChoices(uploadProfile(), "color"), ["blue", "red"]);
  });

  it("offers the class names of a dataset, never its codes", () => {
    const profile = uploadProfile();
    profile.columns[2] = { ...profile.columns[2], examples: ["0", "1", "2"], class_labels: ["a", "b", "c"] };
    assert.deepEqual(classChoices(profile, "label"), ["a", "b", "c"]);
    delete profile.columns[2].class_labels;
    assert.deepEqual(classChoices(profile, "label"), []);
  });

  it("returns nothing without class labels or a known target", () => {
    assert.deepEqual(classChoices(bikeProfile(), "cnt"), []);
    assert.deepEqual(classChoices(bikeProfile(), "nope"), []);
    assert.deepEqual(classChoices(null, "label"), []);
  });

  it("rejects class names that are not a list", () => {
    assert.throws(() => classChoices(uploadProfile(), "label", "a,b"), TypeError);
  });
});

describe("drawsOneClass", () => {
  it("finds a technique of one class", () => {
    assert.equal(drawsOneClass(options(), ["pdp", "m_pdp"]), true);
    assert.equal(drawsOneClass(options(), ["m_pdp"]), true);
  });

  it("is false for stacked techniques only", () => {
    assert.equal(drawsOneClass(options(), ["pdp", "l_pdp"]), false);
  });

  it("is false without techniques", () => {
    assert.equal(drawsOneClass(options(), []), false);
  });

  it("rejects techniques that are not a list and options without techniques", () => {
    assert.throws(() => drawsOneClass(options(), "m_pdp"), TypeError);
    assert.throws(() => drawsOneClass(null, ["m_pdp"]), RangeError);
  });
});

describe("classSelect", () => {
  it("names the first of three classes", () => {
    const select = classSelect(["Adelie", "Chinstrap", "Gentoo"], ["m_pdp"], options());
    assert.equal(select.emptyLabel, "Default class (Adelie)");
  });

  it("names the second of two classes and applies to techniques of one class", () => {
    assert.deepEqual(classSelect(["Adelie", "Gentoo"], ["m_pdp"], options()), {
      emptyLabel: "Default class (Gentoo)",
      disabled: false,
      hint: "Only the techniques of one class draw it. Stacked techniques always draw every class.",
    });
  });

  it("is disabled when only stacked techniques are ticked", () => {
    const select = classSelect(["Adelie"], ["pdp", "l_pdp"], options());
    assert.equal(select.disabled, true);
    assert.match(select.hint, /^Only the techniques of one class draw a single class: tick one to choose it\./);
    assert.match(select.hint, /Stacked techniques always draw every class\.$/);
  });

  it("asks for a run when the classes are unknown", () => {
    const select = classSelect([], ["m_pdp"], options());
    assert.equal(select.emptyLabel, "Default class");
    assert.match(select.hint, /Run once to list the classes\.$/);
  });

  it("rejects choices that are not a list", () => {
    assert.throws(() => classSelect("Adelie", ["m_pdp"], options()), TypeError);
  });
});

describe("decodeUpload", () => {
  it("decodes UTF-8 text", () => {
    const bytes = new TextEncoder().encode("ciudad,año\nMálaga,1\n");
    assert.equal(decodeUpload(bytes, "datos.csv"), "ciudad,año\nMálaga,1\n");
    assert.equal(decodeUpload(bytes.buffer, "datos.csv"), "ciudad,año\nMálaga,1\n");
  });

  it("drops a byte order mark", () => {
    const bytes = new Uint8Array([0xef, 0xbb, 0xbf, ...new TextEncoder().encode("a,b\n")]);
    assert.equal(decodeUpload(bytes, "bom.csv"), "a,b\n");
  });

  it("rejects Latin-1 text with the message of read_table", () => {
    const latin1 = new Uint8Array([...Buffer.from("ciudad,año\nMálaga,1\n", "latin1")]);
    assert.throws(
      () => decodeUpload(latin1, "datos.csv"),
      (error) =>
        error instanceof FgxError &&
        error.type === "ValueError" &&
        error.message === "datos.csv is not UTF-8 text; save it as CSV with UTF-8",
    );
  });

  it("rejects content that is not bytes", () => {
    assert.throws(() => decodeUpload("a,b", "text.csv"), TypeError);
  });
});

describe("checkUpload", () => {
  it("accepts a CSV file", () => {
    assert.equal(checkUpload({ name: "data.csv", size: 1200 }), null);
  });

  it("accepts a TXT file whatever the case", () => {
    assert.equal(checkUpload({ name: "DATA.TXT", size: 10 }), null);
  });

  it("checks the size limits and the extension", () => {
    assert.equal(checkUpload({ name: "a.csv", size: MAX_UPLOAD_BYTES }), null);
    assert.equal(checkUpload({ name: "a.csv", size: 0 }), "The file is empty.");
    assert.match(checkUpload({ name: "a.csv", size: MAX_UPLOAD_BYTES + 1 }), /larger than 50 MB/);
    assert.equal(checkUpload({ name: "a.xlsx", size: 10 }), "Choose a CSV file (.csv or .txt).");
  });

  it("rejects objects that are not files", () => {
    assert.throws(() => checkUpload({ name: "a.csv" }), TypeError);
    assert.throws(() => checkUpload(null), TypeError);
  });
});

describe("base64ToBytes", () => {
  it("decodes text", () => {
    assert.equal(new TextDecoder().decode(base64ToBytes("aGVsbG8=")), "hello");
  });

  it("ignores whitespace and line breaks", () => {
    assert.deepEqual([...base64ToBytes("AAEC\n/w== ")], [0, 1, 2, 255]);
  });

  it("decodes empty text to no bytes", () => {
    assert.equal(base64ToBytes("").length, 0);
  });

  it("rejects invalid data", () => {
    assert.throws(() => base64ToBytes("not base64!"), (error) => error.type === "FigureError");
    assert.throws(() => base64ToBytes(42), TypeError);
  });
});

describe("figureBlob", () => {
  it("returns a PNG blob", async () => {
    const blob = figureBlob(runResult());
    assert.equal(blob.type, "image/png");
    const bytes = new Uint8Array(await blob.arrayBuffer());
    assert.deepEqual([...bytes.slice(1, 4)], [80, 78, 71]);
  });

  it("returns an SVG blob", async () => {
    const svg = '<svg xmlns="http://www.w3.org/2000/svg"></svg>';
    const blob = figureBlob(runResult({ media_type: "image/svg+xml", format: "svg", image_base64: btoa(svg) }));
    assert.equal(blob.type, "image/svg+xml");
    assert.equal(await blob.text(), svg);
  });

  it("rejects an empty figure", () => {
    assert.throws(() => figureBlob(runResult({ image_base64: "" })), /The figure is empty/);
  });

  it("rejects unknown media types and missing results", () => {
    assert.throws(() => figureBlob(runResult({ media_type: "text/html" })), (error) => error.type === "FigureError");
    assert.throws(() => figureBlob(null), FgxError);
  });
});

describe("createFigureUrl", () => {
  it("passes the figure blob to the URL factory", () => {
    let received = null;
    const url = createFigureUrl(runResult(), {
      createObjectURL(blob) {
        received = blob;
        return "blob:test";
      },
    });
    assert.equal(url, "blob:test");
    assert.equal(received.type, "image/png");
  });

  it("works with the platform URL", () => {
    const url = createFigureUrl(runResult());
    assert.match(url, /^blob:/);
    URL.revokeObjectURL(url);
  });

  it("handles SVG figures", () => {
    const result = runResult({ media_type: "image/svg+xml", format: "svg", image_base64: btoa("<svg/>") });
    let type = "";
    createFigureUrl(result, { createObjectURL: (blob) => ((type = blob.type), "blob:x") });
    assert.equal(type, "image/svg+xml");
  });

  it("does not create a URL for an invalid figure", () => {
    let called = false;
    const factory = { createObjectURL: () => ((called = true), "blob:x") };
    assert.throws(() => createFigureUrl(runResult({ image_base64: "%%" }), factory), FgxError);
    assert.equal(called, false);
  });
});

describe("slugify", () => {
  it("lowercases and joins words with dashes", () => {
    assert.equal(slugify("Bike Sharing (daily)"), "bike-sharing-daily");
  });

  it("removes accents", () => {
    assert.equal(slugify("Martínez-Muñoz"), "martinez-munoz");
  });

  it("falls back when nothing is left and trims long text", () => {
    assert.equal(slugify("***"), "data");
    assert.equal(slugify("", "target"), "target");
    const long = slugify(`${"a".repeat(39)} b`);
    assert.equal(long, "a".repeat(39));
  });

  it("propagates errors of values that cannot become text", () => {
    assert.throws(() => slugify({ toString: () => { throw new Error("no text"); } }), /no text/);
  });
});

describe("downloadName", () => {
  it("names a bundled dataset figure", () => {
    assert.equal(downloadName(runResult(), "bike_sharing"), "fgx-bike-sharing-cnt-random-forest.png");
  });

  it("drops the extension of an uploaded file", () => {
    const result = runResult({ format: "svg", target: "Label", model: "mlp" });
    assert.equal(downloadName(result, "My data.v2.csv"), "fgx-my-data-v2-label-mlp.svg");
  });

  it("uses fallbacks for empty names", () => {
    assert.equal(downloadName(runResult({ target: "", model: "" }), ""), "fgx-data-target-model.png");
  });

  it("rejects unknown formats", () => {
    assert.throws(() => downloadName(runResult({ format: "gif" }), "x"), RangeError);
  });
});

describe("formatScore", () => {
  it("formats R²", () => {
    assert.equal(formatScore(runResult()), "R² = 0.873");
  });

  it("formats accuracy", () => {
    assert.equal(formatScore(runResult({ metric_name: "accuracy", test_score: 0.9 })), "Accuracy = 0.900");
  });

  it("explains a missing score", () => {
    assert.equal(formatScore(runResult({ test_score: null })), "R² not available (no test rows)");
  });

  it("rejects unknown metrics", () => {
    assert.throws(() => formatScore(runResult({ metric_name: "mae" })), RangeError);
  });
});

describe("formatSeconds", () => {
  it("keeps one decimal under 10 s", () => {
    assert.equal(formatSeconds(3.24), "3.2 s");
  });

  it("rounds seconds and splits minutes", () => {
    assert.equal(formatSeconds(42.4), "42 s");
    assert.equal(formatSeconds(125), "2 min 5 s");
  });

  it("handles zero and the minute boundary", () => {
    assert.equal(formatSeconds(0), "0.0 s");
    assert.equal(formatSeconds(59.6), "1 min 0 s");
    assert.equal(formatSeconds(119.7), "2 min 0 s");
  });

  it("rejects negative and non-numeric durations", () => {
    assert.throws(() => formatSeconds(-1), RangeError);
    assert.throws(() => formatSeconds(Number.NaN), RangeError);
    assert.throws(() => formatSeconds("3"), RangeError);
  });
});

describe("resultSummary", () => {
  it("uses the model label from the options", () => {
    assert.deepEqual(resultSummary(runResult(), options()), [
      ["Model", "Random forest (regression)"],
      ["Test score", "R² = 0.873"],
      ["Rows", "728 used: 509 to train, 219 to test"],
      ["Explained", "temp, hum"],
      ["Time", "4.2 s"],
    ]);
  });

  it("falls back to the preset name without options", () => {
    const summary = resultSummary(runResult({ model: "knn", problem_type: "classification", metric_name: "accuracy" }));
    assert.equal(summary[0][1], "knn (classification)");
    assert.equal(summary[1][1], "Accuracy = 0.873");
  });

  it("handles no test rows and no features", () => {
    const summary = resultSummary(runResult({ test_score: null, n_test: 0, features: [] }), options());
    assert.equal(summary[1][1], "R² not available (no test rows)");
    assert.equal(summary[3][1], "");
  });

  it("rejects results that are not objects", () => {
    assert.throws(() => resultSummary(null), TypeError);
  });
});

describe("describeError", () => {
  it("describes an Error", () => {
    assert.deepEqual(describeError(new RangeError("too big")), { type: "RangeError", message: "too big" });
  });

  it("keeps the last line of a Python traceback", () => {
    const error = new Error(
      'Traceback (most recent call last):\n  File "<exec>", line 1, in <module>\nValueError: grid_size must be positive\n',
    );
    error.type = "ValueError";
    assert.deepEqual(describeError(error), { type: "ValueError", message: "grid_size must be positive" });
  });

  it("accepts reported objects and strings", () => {
    assert.deepEqual(describeError({ type: "KeyError", message: "'x'" }), { type: "KeyError", message: "'x'" });
    assert.deepEqual(describeError({ message: "plain" }), { type: "Error", message: "plain" });
    assert.deepEqual(describeError(" offline "), { type: "Error", message: "offline" });
  });

  it("never returns an empty message", () => {
    assert.deepEqual(describeError(undefined), { type: "Error", message: "Something went wrong." });
    assert.deepEqual(describeError(new Error("")), { type: "Error", message: "Something went wrong." });
    assert.deepEqual(describeError(42), { type: "Error", message: "Something went wrong." });
  });
});

describe("parseEnvelope", () => {
  it("returns the result of a success", () => {
    assert.deepEqual(parseEnvelope('{"ok": true, "result": {"n_rows": 3}}'), { ok: true, result: { n_rows: 3 } });
  });

  it("returns the error of a failure", () => {
    const text = JSON.stringify({ ok: false, error: { type: "ValueError", message: "bad" } });
    assert.deepEqual(parseEnvelope(text), { ok: false, error: { type: "ValueError", message: "bad" } });
  });

  it("fills a missing result or error detail", () => {
    assert.deepEqual(parseEnvelope('{"ok": true}'), { ok: true, result: null });
    assert.deepEqual(parseEnvelope('{"ok": false}'), {
      ok: false,
      error: { type: "Error", message: "fgx reported an error without a message." },
    });
  });

  it("turns malformed answers into protocol errors", () => {
    for (const text of ["not json", "[1]", '{"result": 1}', undefined]) {
      const envelope = parseEnvelope(text);
      assert.equal(envelope.ok, false);
      assert.equal(envelope.error.type, "ProtocolError");
    }
  });
});

describe("wheelUrl", () => {
  it("resolves the wheel next to the manifest", () => {
    const url = wheelUrl({ wheel: "fgx-1.0.0-py3-none-any.whl" }, "https://jparisu.github.io/fgx/experiments/wheels/");
    assert.equal(url, "https://jparisu.github.io/fgx/experiments/wheels/fgx-1.0.0-py3-none-any.whl");
  });

  it("accepts local version labels", () => {
    const url = wheelUrl({ wheel: "fgx-1.0.1.dev3+g1a2b3c-py3-none-any.whl" }, "http://localhost:8000/wheels/");
    assert.equal(url, "http://localhost:8000/wheels/fgx-1.0.1.dev3+g1a2b3c-py3-none-any.whl");
  });

  it("keeps the folder of the base URL", () => {
    const url = wheelUrl({ wheel: "fgx-1.0.0-py3-none-any.whl" }, "http://localhost/a/b/wheels/");
    assert.equal(new URL(url).pathname, "/a/b/wheels/fgx-1.0.0-py3-none-any.whl");
  });

  it("rejects missing, foreign or path-like wheel names", () => {
    for (const manifest of [null, {}, { wheel: "../fgx-1.0.0.whl" }, { wheel: "numpy-2.0.whl" }, { wheel: "fgx.tar.gz" }]) {
      assert.throws(() => wheelUrl(manifest, "http://localhost/wheels/"), (error) => error.type === "SetupError");
    }
  });
});
