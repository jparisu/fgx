"""Explanation contexts and panels for the layer tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ExplanationConfiguration  # noqa: E402
from fgx.coring.configuring.basing import (  # noqa: E402
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import (  # noqa: E402
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.localiting import (  # noqa: E402
    LocalityConfiguration,
    default_localities,
)
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    Bandwidth,
    CategoricalKernel,
    GaussianKernel,
)
from fgx.visualizing import MatplotlibPanel, PlotlyPanel  # noqa: E402


def _numerical_dataset() -> pd.DataFrame:
    x1 = np.linspace(0.0, 6.0, 40)
    x2 = np.linspace(-1.0, 1.0, 40)
    return pd.DataFrame({"x1": x1, "x2": x2})


@pytest.fixture
def regression() -> ExplanationContext:
    """A regression context studying the numerical feature ``x1``."""
    dataset = _numerical_dataset()

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    feature = NumericalFeatureConfiguration.from_default(dataset, "x1", grid_size=12)
    return ExplanationContext(
        ExplanationConfiguration(RegressionBaseConfiguration(model, dataset), [feature])
    )


@pytest.fixture
def month() -> ExplanationContext:
    """A regression context studying an integer ``month`` (1..12) on its default grid."""
    dataset = pd.DataFrame(
        {"month": np.tile(np.arange(1, 13), 4), "noise": np.linspace(0.0, 1.0, 48)}
    )

    def model(frame: pd.DataFrame) -> np.ndarray:
        return frame["month"].to_numpy(float) + frame["noise"].to_numpy(float)

    feature = NumericalFeatureConfiguration.from_default(dataset, "month")
    return ExplanationContext(
        ExplanationConfiguration(RegressionBaseConfiguration(model, dataset), [feature])
    )


@pytest.fixture
def classification() -> ExplanationContext:
    """A three-class context studying the numerical feature ``x1``."""
    dataset = _numerical_dataset()

    def model(frame: pd.DataFrame) -> np.ndarray:
        x1 = frame["x1"].to_numpy(float)
        low = np.clip(1.0 - x1 / 3.0, 0.0, 1.0)
        high = np.clip(x1 / 3.0 - 1.0, 0.0, 1.0)
        return np.column_stack([low, 1.0 - low - high, high])

    feature = NumericalFeatureConfiguration.from_default(dataset, "x1", grid_size=12)
    base = ClassificationBaseConfiguration(model, dataset, class_names=["low", "mid", "high"])
    return ExplanationContext(ExplanationConfiguration(base, [feature]))


@pytest.fixture
def island() -> Callable[[float], ExplanationContext]:
    """Build a two-class context of a categorical ``island`` with a categorical kernel."""

    def build(smoothing: float) -> ExplanationContext:
        dataset = pd.DataFrame({"island": np.array([0.0, 0.0, 1.0, 1.0, 1.0, 2.0])})

        def model(frame: pd.DataFrame) -> np.ndarray:
            codes = frame["island"].to_numpy(float)
            probability = np.where(codes == 0.0, 0.9, np.where(codes == 1.0, 0.4, 0.1))
            return np.column_stack([probability, 1.0 - probability])

        kernel = CategoricalKernel(
            GaussianKernel(Bandwidth.from_value(1.0)), levels=[3], lambdas=[smoothing]
        )
        feature = CategoricalFeatureConfiguration.from_default(dataset, "island")
        localities = default_localities(dataset, [feature])
        localities["kernel"] = LocalityConfiguration(["island"], kernel)
        base = ClassificationBaseConfiguration(model, dataset, class_names=["A", "B"])
        return ExplanationContext(ExplanationConfiguration(base, [feature], localities))

    return build


@pytest.fixture
def categorical_regression() -> ExplanationContext:
    """A regression context studying the text feature ``island``."""
    dataset = pd.DataFrame({"island": ["c", "a", "b", "a", "c", "a"], "t": np.arange(6.0)})
    values = {"a": 1.0, "b": 2.0, "c": 4.0}

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.array([values[v] for v in frame["island"]]) + frame["t"].to_numpy(float)

    feature = CategoricalFeatureConfiguration.from_default(dataset, "island")
    return ExplanationContext(
        ExplanationConfiguration(RegressionBaseConfiguration(model, dataset), [feature])
    )


@pytest.fixture
def mpl_panel() -> Iterator[MatplotlibPanel]:
    """A matplotlib panel, closed after the test."""
    figure, axes = plt.subplots()
    try:
        yield MatplotlibPanel(axes)
    finally:
        plt.close(figure)


@pytest.fixture
def plotly_panel() -> PlotlyPanel:
    """A plotly panel; the test is skipped without plotly."""
    go = pytest.importorskip("plotly.graph_objects")
    return PlotlyPanel(go.Figure())
