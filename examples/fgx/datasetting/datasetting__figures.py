"""Data of the interactive figures of ``fgx.datasetting``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fgx.datasetting import dataset_names, load_dataset
from fgx.datasetting.synthetic_scenarios import SCENARIOS, sample_scenario

BINS = 20


def column_summary(values: pd.Series) -> dict[str, Any]:
    """A histogram of a numeric column, or the counts of a categorical one."""
    if pd.api.types.is_numeric_dtype(values) and values.nunique() > 8:
        counts, edges = np.histogram(values.dropna().to_numpy(dtype=float), bins=BINS)
        return {"kind": "numeric", "edges": np.round(edges, 4).tolist(), "counts": counts.tolist()}
    counts = values.astype(str).value_counts().sort_index()
    return {"kind": "category", "labels": counts.index.tolist(), "counts": counts.tolist()}


def catalog() -> dict[str, Any]:
    """Every bundled dataset: what it is, and the distribution of each of its columns."""
    datasets = {}
    for name in dataset_names():
        asset = load_dataset(name)
        frame = asset.full_dataframe()
        metadata = asset.metadata()
        datasets[name] = {
            "problem": asset.problem_type(),
            "rows": len(frame),
            "target": asset.target_column(),
            "credit": metadata.credit(),
            "license": metadata.license,
            "columns": {column: column_summary(frame[column]) for column in frame.columns},
        }
    return datasets


def scenarios() -> dict[str, Any]:
    """The four point clouds of the paper's synthetic data."""
    clouds = {}
    for scenario in SCENARIOS:
        data = sample_scenario(scenario, rng=0)
        clouds[scenario] = {
            "x1": np.round(data["x1"], 4).tolist(),
            "x2": np.round(data["x2"], 4).tolist(),
        }
    return clouds


def figure() -> dict[str, Any]:
    """The data of both figures of the package."""
    return {"catalog": catalog(), "scenarios": scenarios()}


FIGURE = figure
ASSETS = {
    "regressing/BikeSharingDatasetAsset": "bike_sharing",
    "regressing/DiabetesDatasetAsset": "diabetes",
    "regressing/ToyRegressionDatasetAsset": "toy_regression",
    "classifying/PenguinsDatasetAsset": "penguins",
    "classifying/IrisDatasetAsset": "iris",
    "classifying/WineDatasetAsset": "wine",
    "classifying/BreastCancerDatasetAsset": "breast_cancer",
    "classifying/ToyClassificationDatasetAsset": "toy_classification",
}
# The package page browses the bundled datasets; each dataset page starts on its own data.
PAGES = {
    "": ("catalog", {}),
    "dataset_catalog": ("catalog", {}),
    "DatasetMetadata": ("catalog", {}),
    **{page: ("catalog", {"dataset": name}) for page, name in ASSETS.items()},
    "synthetic_scenarios": ("scenarios", {}),
    "regressing/SyntheticRegressionDatasetAsset": ("scenarios", {}),
    "classifying/SyntheticClassificationDatasetAsset": ("scenarios", {}),
}
