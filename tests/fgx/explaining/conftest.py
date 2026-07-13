"""Shared fixtures for explaining tests."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ConfigurationContext  # noqa: E402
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

    configuration = ConfigurationContext(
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

    configuration = ConfigurationContext(
        ClassificationBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=8)],
    )
    return ExplanationContext(configuration)
