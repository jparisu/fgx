// Shared test data shaped like the answers of fgx._applying.json_api.
// Every helper returns a fresh copy, so tests can change what they get.

import { DEFAULT_CONFIGURATION, KERNELS } from "../js/state.mjs";

export function options() {
  return {
    version: "1.0.0",
    datasets: [
      {
        name: "bike_sharing",
        label: "Bike sharing",
        task: "regression",
        target: "cnt",
        description: "Daily bike rentals in Washington D.C., 2011-2012.",
        credit: "Fanaee-T and Gama (2013). CC BY 4.0.",
      },
      {
        name: "penguins",
        label: "Palmer penguins",
        task: "classification",
        target: "species",
        description: "Body measurements of three penguin species.",
        credit: "Horst, Hill and Gorman (2020). CC0 1.0.",
      },
    ],
    models: [
      {
        name: "random_forest",
        label: "Random forest",
        parameters: { regression: { n_estimators: 100 }, classification: { n_estimators: 100 } },
      },
      {
        name: "mlp",
        label: "Neural network (MLP)",
        parameters: {
          regression: { hidden_layer_sizes: [64, 32], alpha: 1, max_iter: 2000 },
          classification: { hidden_layer_sizes: [64, 32], alpha: 1, max_iter: 2000 },
        },
      },
      {
        name: "linear",
        label: "Linear",
        parameters: { regression: { alpha: 1 }, classification: { max_iter: 1000 } },
      },
    ],
    techniques: {
      regression: [
        { name: "pdp", label: "PDP", default: true, one_class: false },
        { name: "ice", label: "ICE", default: false, one_class: false },
        { name: "l_pdp", label: "l-PDP", default: true, one_class: false },
      ],
      classification: [
        { name: "pdp", label: "PDP", default: true, one_class: false },
        { name: "l_pdp", label: "l-PDP", default: true, one_class: false },
        { name: "m_pdp", label: "m-PDP", default: false, one_class: true },
      ],
    },
    kernels: [...KERNELS],
    defaults: structuredClone(DEFAULT_CONFIGURATION),
  };
}

export function bikeProfile() {
  return {
    name: "bike_sharing",
    task: "regression",
    target: "cnt",
    n_rows: 728,
    n_columns: 5,
    credit: "Fanaee-T and Gama (2013). CC BY 4.0.",
    columns: [
      {
        name: "season",
        kind: "categorical",
        n_unique: 4,
        n_missing: 0,
        examples: ["WINTER", "SPRING", "SUMMER", "FALL"],
        suggested_type: "categorical",
        period: null,
        class_labels: ["FALL", "SPRING", "SUMMER", "WINTER"],
      },
      {
        name: "mnth",
        kind: "numerical",
        n_unique: 12,
        n_missing: 0,
        examples: ["1", "2", "3", "4", "5"],
        suggested_type: "cyclic",
        period: 12,
        class_labels: ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"],
      },
      {
        name: "temp",
        kind: "numerical",
        n_unique: 498,
        n_missing: 2,
        examples: ["8.18", "9.08", "1.23", "1.6", "5.3"],
        suggested_type: "numerical",
        period: null,
        class_labels: null,
      },
      {
        name: "hum",
        kind: "numerical",
        n_unique: 595,
        n_missing: 0,
        examples: ["80.58", "69.61", "43.73", "59.04", "43.7"],
        suggested_type: "numerical",
        period: null,
        class_labels: null,
      },
      {
        name: "cnt",
        kind: "numerical",
        n_unique: 695,
        n_missing: 0,
        examples: ["985", "801", "1349", "1562", "1600"],
        suggested_type: "numerical",
        period: null,
        class_labels: null,
      },
    ],
  };
}

export function uploadProfile() {
  return {
    name: "shapes.csv",
    task: null,
    target: null,
    n_rows: 6,
    n_columns: 3,
    credit: "",
    columns: [
      {
        name: "size",
        kind: "numerical",
        n_unique: 6,
        n_missing: 0,
        examples: ["1.5", "2.0", "3.1", "0.4", "2.2"],
        suggested_type: "numerical",
        period: null,
        class_labels: ["0.4", "1.5", "2.0", "2.2", "3.1", "4.8"],
      },
      {
        name: "color",
        kind: "categorical",
        n_unique: 2,
        n_missing: 1,
        examples: ["red", "blue"],
        suggested_type: "categorical",
        period: null,
        class_labels: ["blue", "red"],
      },
      {
        name: "label",
        kind: "numerical",
        n_unique: 2,
        n_missing: 0,
        examples: ["1", "0"],
        suggested_type: "categorical",
        period: null,
        class_labels: ["0", "1"],
      },
    ],
  };
}

/** Form state of the page right after loading the bike sharing profile. */
export function bikeForm(columns) {
  return {
    source: "bundled",
    dataset: "bike_sharing",
    upload: null,
    target: "cnt",
    task: "auto",
    columns,
    missing: "impute",
    maxRows: "2000",
    testSize: "0.3",
    scaleNumeric: "auto",
    model: "random_forest",
    parameters: [{ name: "n_estimators", kind: "number", defaultValue: 100, text: "100", checked: false }],
    techniques: ["pdp", "l_pdp"],
    explainSplit: "test",
    explainRows: "300",
    gridSize: "50",
    kernel: "gaussian",
    bandwidthFactor: "1",
    categoricalSmoothing: "0.1",
    className: "",
    distribution: true,
    seed: "0",
    format: "png",
    dpi: "110",
    width: "",
    height: "",
  };
}

/** A run result as returned by run_json (the image is a 1x1 PNG). */
export function runResult(overrides = {}) {
  return {
    image_base64:
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=",
    media_type: "image/png",
    format: "png",
    problem_type: "regression",
    target: "cnt",
    features: ["temp", "hum"],
    class_names: [],
    model: "random_forest",
    metric_name: "R2",
    test_score: 0.8734,
    n_rows: 728,
    n_train: 509,
    n_test: 219,
    credit: "Fanaee-T and Gama (2013). CC BY 4.0.",
    warnings: [],
    elapsed_seconds: 4.21,
    python_code: "import fgx\n",
    ...overrides,
  };
}
