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


@pytest.mark.plotly
def test_surface_render_plotly_trace_count() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    canvas = PlotlyCanvas(go.Figure())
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


@pytest.mark.plotly
def test_facade_plotly_renders() -> None:
    pytest.importorskip("plotly")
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


# ---------------------------------------------------------------------------
# Unsupported feature values, context reuse and export
# ---------------------------------------------------------------------------


def _gap_context(calls: list[int] | None = None) -> ExplanationContext:
    x1 = np.concatenate([np.linspace(0.0, 1.0, 30), np.linspace(4.0, 5.0, 30)])
    dataset = pd.DataFrame({"x1": x1, "x2": np.tile(np.linspace(-1.0, 1.0, 30), 2)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        if calls is not None:
            calls.append(len(frame))
        return np.sin(frame["x1"].to_numpy(float)) + frame["x2"].to_numpy(float)

    return ExplanationContext(
        ConfigurationContext(RegressionBaseConfiguration(model=model, dataset=dataset))
    )


def _render(context: ExplanationContext, locality: str, n_ridges: int) -> MatplotlibCanvas:
    figure = matplotlib.pyplot.figure()
    canvas = MatplotlibCanvas(figure.add_subplot(projection="3d"))
    single = ExplanationContext(
        ConfigurationContext(
            context.configuration_context.base_configuration,
            [
                NumericalFeatureConfiguration.from_default(
                    context.configuration_context.base_configuration.dataset, "x1", n_points=51
                )
            ],
        )
    )
    explanation = single.generate(locality)
    summary = ExplanationSummary(explanation, "x1")
    raw_x = single.configuration_context.base_configuration.dataset["x1"].to_numpy(float)
    FeatureDistributionSurface().render(
        explanation,
        summary,
        raw_x,
        np.sin(raw_x),
        canvas,
        "matplotlib",
        params={"n_ridges": n_ridges, "show_wall": False},
    )
    return canvas


def test_surface_skips_unsupported_ridges() -> None:
    # Every grid value is a ridge; the empty m-PDP bins between 1 and 4 get none.
    canvas = _render(_gap_context(), "marginal", 51)
    explanation_ridges = len(canvas.ax().collections) - 1  # minus the ground scatter
    assert 0 < explanation_ridges < 51
    matplotlib.pyplot.close(canvas.ax().get_figure())


def test_surface_keeps_every_supported_ridge() -> None:
    canvas = _render(_gap_context(), "kernel", 51)  # Gaussian weights are never zero
    assert len(canvas.ax().collections) - 1 == 51
    matplotlib.pyplot.close(canvas.ax().get_figure())


def test_surface_with_no_supported_ridge_draws_ground_layers_only() -> None:
    from fgx.mathing.localiting.marginalizing import MarginalLocality

    context = _gap_context()
    single = ExplanationContext(
        ConfigurationContext(
            context.configuration_context.base_configuration,
            [NumericalFeatureConfiguration("x1", np.array([2.0, 2.5, 3.0]))],
        )
    )
    single.locality_context.registry.remove("marginal")
    single.locality_context.register(
        "marginal",
        MarginalLocality([np.array([1.5, 3.5])], dimension_independence="multiplication"),
    )
    explanation = single.generate("marginal")
    summary = ExplanationSummary(explanation, "x1")
    figure = matplotlib.pyplot.figure()
    canvas = MatplotlibCanvas(figure.add_subplot(projection="3d"))
    FeatureDistributionSurface().render(
        explanation, summary, np.array([0.0]), np.array([0.0]), canvas, "matplotlib"
    )
    assert len(canvas.ax().collections) == 2  # ground scatter + empty-K wall
    matplotlib.pyplot.close(figure)


def test_facade_m_pdp_with_empty_bins_renders() -> None:
    plot = FeatureDistributionSurfacePlot(_gap_context(), "x1", technique="m-PDP").render()
    assert plot.canvas() is not None
    matplotlib.pyplot.close(plot.canvas().ax().get_figure())


def test_facade_reuses_a_single_feature_source_context() -> None:
    from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel

    context = _context()
    custom = GaussianKernel(Bandwidth.from_value(9.0))
    context.locality_context.registry.remove("kernel")
    context.locality_context.register("kernel", custom)
    plot = FeatureDistributionSurfacePlot(context, "x1")
    assert plot._feature_context() is context


def test_facade_derives_a_context_for_an_unconfigured_feature() -> None:
    calls: list[int] = []
    context = _gap_context(calls)
    plot = FeatureDistributionSurfacePlot(context, "x2", technique="PDP")
    derived = plot._feature_context()
    assert derived is not context
    assert derived.configuration_context.features_to_study() == ["x2"]
    plot.render()
    plot.render()
    assert calls.count(60) == 1  # reference predictions are cached
    matplotlib.pyplot.close("all")


def test_facade_to_bytes() -> None:
    plot = FeatureDistributionSurfacePlot(_context(), "x1")
    assert plot.to_bytes("png").startswith(b"\x89PNG")
    assert plot.to_bytes("svg").startswith(b"<?xml")
    with pytest.raises(ValueError):
        plot.to_bytes("docx")
    matplotlib.pyplot.close("all")


def test_facade_invalid_class_selector_raises() -> None:
    plot = FeatureDistributionSurfacePlot(_context(), "x1", class_selector="nope")
    with pytest.raises((KeyError, ValueError)):
        plot.render()


# ---------------------------------------------------------------------------
# Non-string column labels and close()
# ---------------------------------------------------------------------------


def _integer_labelled_context() -> ExplanationContext:
    """A regression context over ``pd.DataFrame(array)``: columns ``0`` and ``1``."""
    dataset = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 2)))

    def model(frame: pd.DataFrame) -> np.ndarray:
        return 2.0 * frame[0].to_numpy(float) + frame[1].to_numpy(float)

    return ExplanationContext(
        ConfigurationContext(RegressionBaseConfiguration(model=model, dataset=dataset))
    )


@pytest.mark.parametrize("feature", ["0", 0])
def test_facade_finds_an_integer_column_label(feature: str | int, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "integer_label.png"
    plot = FeatureDistributionSurfacePlot(_integer_labelled_context(), feature, technique="PDP")
    plot.save(str(path))
    assert path.read_bytes()[:4] == b"\x89PNG"
    assert plot.canvas().ax().get_xlabel() == "0"  # type: ignore[attr-defined]
    plot.close()


def test_facade_missing_integer_column_label_raises() -> None:
    with pytest.raises(KeyError):
        FeatureDistributionSurfacePlot(_integer_labelled_context(), "2").render()


def test_facade_close_releases_the_figure() -> None:
    before = len(matplotlib.pyplot.get_fignums())
    plot = FeatureDistributionSurfacePlot(_context(), "x1").render()
    assert len(matplotlib.pyplot.get_fignums()) == before + 1
    plot.close()
    assert len(matplotlib.pyplot.get_fignums()) == before
    assert plot.to_bytes("png").startswith(b"\x89PNG")  # drawn again
    plot.close()
    assert len(matplotlib.pyplot.get_fignums()) == before


def test_facade_close_before_rendering_does_nothing_edge_case() -> None:
    before = len(matplotlib.pyplot.get_fignums())
    plot = FeatureDistributionSurfacePlot(_context(), "x1")
    plot.close()
    plot.close()
    assert len(matplotlib.pyplot.get_fignums()) == before


@pytest.mark.plotly
def test_facade_close_keeps_a_plotly_figure() -> None:
    pytest.importorskip("plotly")
    plot = FeatureDistributionSurfacePlot(_context(), "x1", backend="plotly")
    canvas = plot.canvas()
    plot.close()
    assert plot.canvas() is canvas
