"""Unit tests for the 3D feature-distribution surface renderer and facade."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ConfigurationContext  # noqa: E402
from fgx.coring.configuring.basing import RegressionBaseConfiguration  # noqa: E402
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
from fgx.coring.summarizing import ExplanationSummary  # noqa: E402
from fgx.explaining import (  # noqa: E402
    FeatureDistributionSurface,
    FeatureDistributionSurfacePlot,
)
from fgx.visualizing import MatplotlibCanvas, PlotlyCanvas  # noqa: E402

N_BINS = 8


def _context() -> ExplanationContext:
    rng = np.random.default_rng(0)
    dataset = pd.DataFrame({"x1": np.linspace(-3.0, 3.0, 80), "x2": rng.normal(size=80)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ConfigurationContext(
        RegressionBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=N_BINS)],
    )
    return ExplanationContext(configuration)


# ---------------------------------------------------------------------------
# FeatureDistributionSurface
# ---------------------------------------------------------------------------


def test_default_params_has_expected_keys() -> None:
    params = FeatureDistributionSurface().default_params()
    assert params["palette"] == "viridis"
    assert set(params) >= {"area_alpha", "line_color", "scatter_color", "y_points"}


def test_surface_render_matplotlib_layer_counts() -> None:
    figure = matplotlib.pyplot.figure()
    axes = figure.add_subplot(projection="3d")
    canvas = MatplotlibCanvas(axes)
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary(explanation, "x1")
    raw_x = context.configuration_context.base_configuration.dataset["x1"].to_numpy(float)
    raw_y = np.sin(raw_x)

    FeatureDistributionSurface().render(explanation, summary, raw_x, raw_y, canvas, "matplotlib")

    # one area + one outline per feature value, plus a ground scatter, a ground
    # line, and the normalization-factor wall (one area + one line).
    assert len(axes.collections) == N_BINS + 2
    assert len(axes.lines) == N_BINS + 2
    matplotlib.pyplot.close(figure)


def test_surface_render_plotly_trace_count() -> None:
    canvas = PlotlyCanvas(__import__("plotly.graph_objects", fromlist=["Figure"]).Figure())
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary(explanation, "x1")
    raw_x = context.configuration_context.base_configuration.dataset["x1"].to_numpy(float)
    raw_y = np.sin(raw_x)

    FeatureDistributionSurface().render(explanation, summary, raw_x, raw_y, canvas, "plotly")

    # mesh + outline per ridge, plus ground scatter, ground line, and the
    # normalization-factor wall (mesh + line).
    assert len(canvas.fig().data) == 2 * N_BINS + 4


def test_surface_render_respects_param_override() -> None:
    figure = matplotlib.pyplot.figure()
    axes = figure.add_subplot(projection="3d")
    canvas = MatplotlibCanvas(axes)
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary(explanation, "x1")
    raw_x = context.configuration_context.base_configuration.dataset["x1"].to_numpy(float)
    raw_y = np.sin(raw_x)

    FeatureDistributionSurface().render(
        explanation, summary, raw_x, raw_y, canvas, "matplotlib", params={"y_points": 20}
    )
    assert len(axes.collections) == N_BINS + 2
    matplotlib.pyplot.close(figure)


def test_surface_wall_can_be_disabled() -> None:
    figure = matplotlib.pyplot.figure()
    axes = figure.add_subplot(projection="3d")
    canvas = MatplotlibCanvas(axes)
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary(explanation, "x1")
    raw_x = context.configuration_context.base_configuration.dataset["x1"].to_numpy(float)
    raw_y = np.sin(raw_x)

    FeatureDistributionSurface().render(
        explanation, summary, raw_x, raw_y, canvas, "matplotlib", params={"show_wall": False}
    )
    # without the wall: one fewer area collection and one fewer line.
    assert len(axes.collections) == N_BINS + 1
    assert len(axes.lines) == N_BINS + 1
    matplotlib.pyplot.close(figure)


def test_surface_render_rejects_unknown_backend() -> None:
    figure = matplotlib.pyplot.figure()
    axes = figure.add_subplot(projection="3d")
    canvas = MatplotlibCanvas(axes)
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary(explanation, "x1")
    with pytest.raises(ValueError):
        FeatureDistributionSurface().render(
            explanation, summary, np.array([0.0]), np.array([0.0]), canvas, "svg"
        )
    matplotlib.pyplot.close(figure)


# ---------------------------------------------------------------------------
# FeatureDistributionSurfacePlot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("technique", ["PDP", "l-PDP", "m-PDP"])
def test_facade_matplotlib_renders(technique: str) -> None:
    plot = FeatureDistributionSurfacePlot(_context(), "x1", technique=technique).render()
    canvas = plot.canvas()
    assert isinstance(canvas, MatplotlibCanvas)
    assert len(canvas.ax().collections) == N_BINS + 2
    matplotlib.pyplot.close(canvas.ax().get_figure())


def test_facade_plotly_renders() -> None:
    plot = FeatureDistributionSurfacePlot(
        _context(), "x1", technique="l-PDP", backend="plotly"
    ).render()
    assert isinstance(plot.canvas(), PlotlyCanvas)
    assert len(plot.canvas().fig().data) == 2 * N_BINS + 4


def test_facade_title_is_technique_matplotlib() -> None:
    plot = FeatureDistributionSurfacePlot(_context(), "x1", technique="m-PDP").render()
    assert plot.canvas().ax().get_title() == "m-PDP"
    matplotlib.pyplot.close(plot.canvas().ax().get_figure())


def test_facade_save_writes_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "surface.png"
    FeatureDistributionSurfacePlot(_context(), "x1").save(str(path))
    assert path.exists() and path.stat().st_size > 0


def test_facade_rejects_unknown_technique() -> None:
    with pytest.raises(ValueError):
        FeatureDistributionSurfacePlot(_context(), "x1", technique="nope")


def _fine_context(n_bins: int) -> ExplanationContext:
    rng = np.random.default_rng(0)
    dataset = pd.DataFrame({"x1": np.linspace(-3.0, 3.0, 80), "x2": rng.normal(size=80)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ConfigurationContext(
        RegressionBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=n_bins)],
    )
    return ExplanationContext(configuration)


def test_surface_caps_ridges_on_fine_grid() -> None:
    figure = matplotlib.pyplot.figure()
    axes = figure.add_subplot(projection="3d")
    canvas = MatplotlibCanvas(axes)
    context = _fine_context(40)
    explanation = context.generate("kernel")
    summary = ExplanationSummary(explanation, "x1")
    raw_x = context.configuration_context.base_configuration.dataset["x1"].to_numpy(float)
    raw_y = np.sin(raw_x)

    FeatureDistributionSurface().render(
        explanation, summary, raw_x, raw_y, canvas, "matplotlib", params={"n_ridges": 12}
    )
    # 12 subsampled ridge areas (+ ground scatter + wall area); not 40 values.
    assert len(axes.collections) == 12 + 2
    matplotlib.pyplot.close(figure)
