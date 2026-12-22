"""Shared fixtures for explaining tests."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ExplanationConfiguration  # noqa: E402
from fgx.coring.configuring.basing import (  # noqa: E402
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():  # type: ignore[no-untyped-def]
    """Close any matplotlib figures the facade opened during a test."""
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


def _dataset() -> pd.DataFrame:
    grid = np.linspace(0.0, 6.0, 40)
    other = np.linspace(-1.0, 1.0, 40)
    return pd.DataFrame({"x1": grid, "x2": other})


@pytest.fixture
def regression_context() -> ExplanationContext:
    """A two-feature regression explanation context."""
    dataset = _dataset()

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(model=model, dataset=dataset),
        [
            NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=8),
            NumericalFeatureConfiguration.from_default(dataset, "x2", n_bins=8),
        ],
    )
    return ExplanationContext(configuration)


@pytest.fixture
def classification_context() -> ExplanationContext:
    """A single-feature classification explanation context."""
    dataset = _dataset()

    def model(frame: pd.DataFrame) -> np.ndarray:
        probability = 1.0 / (1.0 + np.exp(-(frame["x1"].to_numpy(float) - 3.0)))
        return np.column_stack([1.0 - probability, probability])

    configuration = ExplanationConfiguration(
        ClassificationBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=8)],
    )
    return ExplanationContext(configuration)


def _string_dataset() -> pd.DataFrame:
    x1 = np.linspace(0.0, 6.0, 45)
    island = np.array(["Torgersen", "Biscoe", "Dream"] * 15, dtype=object)
    return pd.DataFrame({"x1": x1, "island": island})


@pytest.fixture
def string_classification_context() -> ExplanationContext:
    """A 3-class model over a numerical ``x1`` and a string ``island`` column.

    The context studies no feature, so the grid plot builds every feature
    configuration itself.
    """
    dataset = _string_dataset()
    shift = {"Biscoe": 0.0, "Dream": 1.5, "Torgersen": -1.5}

    def model(frame: pd.DataFrame) -> np.ndarray:
        x1 = frame["x1"].to_numpy(float)
        offset = np.array([shift[value] for value in frame["island"]], dtype=float)
        scores = np.column_stack([-(x1 - 1.0) + offset, np.zeros_like(x1), x1 - 5.0 - offset])
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    configuration = ExplanationConfiguration(
        ClassificationBaseConfiguration(
            model=model, dataset=dataset, class_names=["Adelie", "Chinstrap", "Gentoo"]
        )
    )
    return ExplanationContext(configuration)


@pytest.fixture
def gap_context() -> ExplanationContext:
    """A regression context whose ``x1`` has no data between 1.0 and 4.0."""
    x1 = np.concatenate([np.linspace(0.0, 1.0, 30), np.linspace(4.0, 5.0, 30)])
    dataset = pd.DataFrame({"x1": x1, "x2": np.tile(np.linspace(-1.0, 1.0, 30), 2)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + frame["x2"].to_numpy(float)

    return ExplanationContext(
        ExplanationConfiguration(RegressionBaseConfiguration(model=model, dataset=dataset))
    )
