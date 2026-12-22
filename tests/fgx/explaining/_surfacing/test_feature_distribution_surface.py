"""Unit tests for the 3D feature-distribution surface renderer and facade."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ExplanationConfiguration  # noqa: E402
from fgx.coring.configuring.basing import RegressionBaseConfiguration  # noqa: E402
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
from fgx.coring.configuring.localiting import LocalityConfiguration  # noqa: E402
from fgx.coring.FGXplanation import FGXplanation  # noqa: E402
from fgx.coring.PredictionHyperPlane import PredictionHyperPlane  # noqa: E402
from fgx.explaining._surfacing import (  # noqa: E402
    FeatureDistributionSurface,
    FeatureDistributionSurfacePlot,
)
from fgx.explaining._surfacing.FeatureDistributionSurface import (  # noqa: E402
    _ridge_distributions,
)
from fgx.explaining.summarizing import ExplanationSummary1D  # noqa: E402
from fgx.mathing.dataholding import Grid, HyperPlane  # noqa: E402
from fgx.mathing.distributing.sampling import WeightedKDEDistribution  # noqa: E402
from fgx.visualizing import MatplotlibPanel, PlotlyPanel  # noqa: E402

N_BINS = 8


def _context() -> ExplanationContext:
    rng = np.random.default_rng(0)
    dataset = pd.DataFrame({"x1": np.linspace(-3.0, 3.0, 80), "x2": rng.normal(size=80)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ExplanationConfiguration(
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
    canvas = MatplotlibPanel(axes)
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary1D(explanation)
    raw_x = context.configuration.base_configuration.dataset["x1"].to_numpy(float)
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
    canvas = PlotlyPanel(go.Figure())
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary1D(explanation)
    raw_x = context.configuration.base_configuration.dataset["x1"].to_numpy(float)
    raw_y = np.sin(raw_x)

    FeatureDistributionSurface().render(explanation, summary, raw_x, raw_y, canvas, "plotly")

    # mesh + outline per ridge, plus ground scatter, ground line, and the
    # normalization-factor wall (mesh + line).
    assert len(canvas.fig().data) == 2 * N_BINS + 4


def test_surface_render_respects_param_override() -> None:
    figure = matplotlib.pyplot.figure()
    axes = figure.add_subplot(projection="3d")
    canvas = MatplotlibPanel(axes)
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary1D(explanation)
    raw_x = context.configuration.base_configuration.dataset["x1"].to_numpy(float)
    raw_y = np.sin(raw_x)

    FeatureDistributionSurface().render(
        explanation, summary, raw_x, raw_y, canvas, "matplotlib", params={"y_points": 20}
    )
    assert len(axes.collections) == N_BINS + 2
    matplotlib.pyplot.close(figure)


def test_surface_wall_can_be_disabled() -> None:
    figure = matplotlib.pyplot.figure()
    axes = figure.add_subplot(projection="3d")
    canvas = MatplotlibPanel(axes)
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary1D(explanation)
    raw_x = context.configuration.base_configuration.dataset["x1"].to_numpy(float)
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
    canvas = MatplotlibPanel(axes)
    context = _context()
    explanation = context.generate("kernel")
    summary = ExplanationSummary1D(explanation)
    with pytest.raises(ValueError):
        FeatureDistributionSurface().render(
            explanation, summary, np.array([0.0]), np.array([0.0]), canvas, "svg"
        )
    matplotlib.pyplot.close(figure)


# ---------------------------------------------------------------------------
# The ridge distributions: one weighted KDE per drawn feature value
# ---------------------------------------------------------------------------


def _explanation(predictions: np.ndarray, weights: np.ndarray) -> FGXplanation:
    grid = Grid(
        {
            "x1": np.arange(predictions.shape[0], dtype=float),
            "dataset_index": np.arange(predictions.shape[1]),
        }
    )
    return FGXplanation(HyperPlane(grid, predictions), HyperPlane(grid, weights))


def test_ridge_distributions_follow_the_weighted_predictions() -> None:
    predictions = np.array([[0.0, 0.1, 5.0], [9.0, 9.1, 9.2]])
    weights = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])

    first, second = _ridge_distributions(_explanation(predictions, weights), np.array([0, 1]))

    assert isinstance(first, WeightedKDEDistribution)
    assert first.pdf(np.array([0.05])) > first.pdf(np.array([5.0]))
    assert second.pdf(np.array([9.1])) > second.pdf(np.array([0.05]))


def test_ridge_distributions_of_a_classification_use_its_first_class() -> None:
    explanation = _context().generate("kernel")
    grid = explanation.predictions.grid()
    target = explanation.for_class("target")
    two_classes = FGXplanation(
        PredictionHyperPlane(
            grid,
            {"first": target.predictions._values, "second": -target.predictions._values},
        ),
        explanation.weights,
    )

    from_two = _ridge_distributions(two_classes, np.array([3]))[0]
    from_first = _ridge_distributions(target, np.array([3]))[0]

    y = np.linspace(-2.0, 2.0, 9)
    np.testing.assert_allclose(from_two.pdfs(y), from_first.pdfs(y))


def test_ridge_distributions_of_constant_or_single_predictions_use_unit_width_edge_case() -> None:
    constant = _explanation(np.full((1, 4), 5.0), np.ones((1, 4)))
    single = _explanation(np.array([[2.0]]), np.ones((1, 1)))

    for explanation, center in ((constant, 5.0), (single, 2.0)):
        kde = _ridge_distributions(explanation, np.array([0]))[0]
        assert kde.pdf(np.array([center])) == pytest.approx(1.0 / np.sqrt(2.0 * np.pi))


def test_ridge_distributions_without_selected_values_edge_case() -> None:
    explanation = _explanation(np.ones((2, 3)), np.ones((2, 3)))

    assert _ridge_distributions(explanation, np.array([], dtype=int)) == []


def test_ridge_distributions_reject_negative_weights() -> None:
    explanation = _explanation(np.ones((1, 2)), np.array([[1.0, -1.0]]))

    with pytest.raises(ValueError, match="non-negative"):
        _ridge_distributions(explanation, np.array([0]))


# ---------------------------------------------------------------------------
# FeatureDistributionSurfacePlot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("technique", ["PDP", "l-PDP", "m-PDP"])
def test_facade_matplotlib_renders(technique: str) -> None:
    plot = FeatureDistributionSurfacePlot(_context(), technique=technique).render()
    canvas = plot.panel()
    assert isinstance(canvas, MatplotlibPanel)
    assert len(canvas.ax().collections) == N_BINS + 2
    matplotlib.pyplot.close(canvas.ax().get_figure())


@pytest.mark.plotly
def test_facade_plotly_renders() -> None:
    pytest.importorskip("plotly")
    plot = FeatureDistributionSurfacePlot(_context(), technique="l-PDP", backend="plotly").render()
    assert isinstance(plot.panel(), PlotlyPanel)
    assert len(plot.panel().fig().data) == 2 * N_BINS + 4


def test_facade_title_is_technique_matplotlib() -> None:
    plot = FeatureDistributionSurfacePlot(_context(), technique="m-PDP").render()
    assert plot.panel().ax().get_title() == "m-PDP"
    matplotlib.pyplot.close(plot.panel().ax().get_figure())


def test_facade_save_writes_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "surface.png"
    FeatureDistributionSurfacePlot(_context()).save(str(path))
    assert path.exists() and path.stat().st_size > 0


def test_facade_rejects_unknown_technique() -> None:
    with pytest.raises(ValueError):
        FeatureDistributionSurfacePlot(_context(), technique="nope")


def _fine_context(n_bins: int) -> ExplanationContext:
    rng = np.random.default_rng(0)
    dataset = pd.DataFrame({"x1": np.linspace(-3.0, 3.0, 80), "x2": rng.normal(size=80)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=n_bins)],
    )
    return ExplanationContext(configuration)


def test_surface_caps_ridges_on_fine_grid() -> None:
    figure = matplotlib.pyplot.figure()
    axes = figure.add_subplot(projection="3d")
    canvas = MatplotlibPanel(axes)
    context = _fine_context(40)
    explanation = context.generate("kernel")
    summary = ExplanationSummary1D(explanation)
    raw_x = context.configuration.base_configuration.dataset["x1"].to_numpy(float)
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
        ExplanationConfiguration(RegressionBaseConfiguration(model=model, dataset=dataset))
    )


def _render(context: ExplanationContext, locality: str, n_ridges: int) -> MatplotlibPanel:
    figure = matplotlib.pyplot.figure()
    canvas = MatplotlibPanel(figure.add_subplot(projection="3d"))
    single = ExplanationContext(
        ExplanationConfiguration(
            context.configuration.base_configuration,
            [
                NumericalFeatureConfiguration.from_default(
                    context.configuration.base_configuration.dataset, "x1", n_points=51
                )
            ],
        )
    )
    explanation = single.generate(locality)
    summary = ExplanationSummary1D(explanation)
    raw_x = single.configuration.base_configuration.dataset["x1"].to_numpy(float)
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
    bins = MarginalLocality([np.array([1.5, 3.5])], dimension_independence="multiplication")
    single = ExplanationContext(
        ExplanationConfiguration(
            context.configuration.base_configuration,
            [NumericalFeatureConfiguration("x1", np.array([2.0, 2.5, 3.0]))],
            {"marginal": LocalityConfiguration(["x1"], bins)},
        )
    )
    explanation = single.generate("marginal")
    summary = ExplanationSummary1D(explanation)
    figure = matplotlib.pyplot.figure()
    canvas = MatplotlibPanel(figure.add_subplot(projection="3d"))
    FeatureDistributionSurface().render(
        explanation, summary, np.array([0.0]), np.array([0.0]), canvas, "matplotlib"
    )
    assert len(canvas.ax().collections) == 2  # ground scatter + empty-K wall
    matplotlib.pyplot.close(figure)


def test_facade_m_pdp_with_empty_bins_renders() -> None:
    base = _gap_context().configuration.base_configuration
    plot = FeatureDistributionSurfacePlot.from_default(base, "x1", technique="m-PDP").render()
    assert plot.panel() is not None
    matplotlib.pyplot.close(plot.panel().ax().get_figure())


def test_facade_uses_the_given_context_and_its_localities() -> None:
    from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel

    source = _context()
    custom = GaussianKernel(Bandwidth.from_value(9.0))
    context = ExplanationContext(
        ExplanationConfiguration(
            source.configuration.base_configuration,
            source.configuration.feature_configurations,
            {"kernel": LocalityConfiguration(["x1"], custom)},
        )
    )
    plot = FeatureDistributionSurfacePlot(context)
    assert plot._context is context
    assert plot.render().panel() is not None
    matplotlib.pyplot.close("all")


def test_facade_from_default_builds_the_context_of_one_feature() -> None:
    calls: list[int] = []
    base = _gap_context(calls).configuration.base_configuration
    plot = FeatureDistributionSurfacePlot.from_default(base, "x2", technique="PDP")
    assert plot._context.configuration.features_to_study() == ["x2"]
    plot.render()
    plot.render()
    assert calls.count(60) == 1  # reference predictions are cached
    matplotlib.pyplot.close("all")


def test_facade_from_default_keeps_a_given_feature_configuration_edge_case() -> None:
    base = _gap_context().configuration.base_configuration
    x1 = NumericalFeatureConfiguration("x1", np.array([0.5, 4.5]))

    plot = FeatureDistributionSurfacePlot.from_default(base, x1)

    assert plot._context.configuration.feature_configurations == [x1]


def test_facade_rejects_contexts_that_do_not_study_one_feature() -> None:
    with pytest.raises(ValueError, match="exactly one feature"):
        FeatureDistributionSurfacePlot(_gap_context())
    with pytest.raises(TypeError, match="ExplanationContext"):
        FeatureDistributionSurfacePlot("context")  # type: ignore[arg-type]


def test_facade_to_bytes() -> None:
    plot = FeatureDistributionSurfacePlot(_context())
    assert plot.to_bytes("png").startswith(b"\x89PNG")
    assert plot.to_bytes("svg").startswith(b"<?xml")
    with pytest.raises(ValueError):
        plot.to_bytes("docx")
    matplotlib.pyplot.close("all")


def test_facade_invalid_class_selector_raises() -> None:
    plot = FeatureDistributionSurfacePlot(_context(), class_selector="nope")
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
        ExplanationConfiguration(RegressionBaseConfiguration(model=model, dataset=dataset))
    )


@pytest.mark.parametrize("feature", ["0", 0])
def test_facade_finds_an_integer_column_label(feature: str | int, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "integer_label.png"
    base = _integer_labelled_context().configuration.base_configuration
    plot = FeatureDistributionSurfacePlot.from_default(base, feature, technique="PDP")
    plot.save(str(path))
    assert path.read_bytes()[:4] == b"\x89PNG"
    assert plot.panel().ax().get_xlabel() == "0"  # type: ignore[attr-defined]
    plot.close()


def test_facade_missing_integer_column_label_raises() -> None:
    with pytest.raises(KeyError):
        FeatureDistributionSurfacePlot.from_default(
            _integer_labelled_context().configuration.base_configuration, "2"
        )


def test_facade_close_releases_the_figure() -> None:
    before = len(matplotlib.pyplot.get_fignums())
    plot = FeatureDistributionSurfacePlot(_context()).render()
    assert len(matplotlib.pyplot.get_fignums()) == before + 1
    plot.close()
    assert len(matplotlib.pyplot.get_fignums()) == before
    assert plot.to_bytes("png").startswith(b"\x89PNG")  # drawn again
    plot.close()
    assert len(matplotlib.pyplot.get_fignums()) == before


def test_facade_close_before_rendering_does_nothing_edge_case() -> None:
    before = len(matplotlib.pyplot.get_fignums())
    plot = FeatureDistributionSurfacePlot(_context())
    plot.close()
    plot.close()
    assert len(matplotlib.pyplot.get_fignums()) == before


@pytest.mark.plotly
def test_facade_close_keeps_a_plotly_figure() -> None:
    pytest.importorskip("plotly")
    plot = FeatureDistributionSurfacePlot(_context(), backend="plotly")
    canvas = plot.panel()
    plot.close()
    assert plot.panel() is canvas
