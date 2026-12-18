"""Unit tests for histogram and stacked-histogram elements."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    Histogram,
    HistogramParameter,
    MatplotlibCanvas,
    PlotlyCanvas,
    StackedHistogram,
    StackedHistogramParameter,
)

RED = Color.from_name("red")
BLUE = Color.from_name("blue")
NAN = float("nan")


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------


def test_histogram_matplotlib_adds_patches(mpl_canvas: MatplotlibCanvas) -> None:
    Histogram([1, 2, 2, 3, 3, 3], bins=3, params=HistogramParameter(color=RED)).render_matplotlib(
        mpl_canvas
    )
    assert len(mpl_canvas.ax().patches) == 3


def test_histogram_plotly_bars_match_numpy(plotly_canvas: PlotlyCanvas) -> None:
    data = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 7.5]
    Histogram(data, bins=4, params=HistogramParameter(color=RED)).render_plotly(plotly_canvas)
    trace = plotly_canvas.fig().data[0]
    counts, edges = np.histogram(data, bins=4)
    assert trace.type == "bar"
    np.testing.assert_allclose(trace.y, counts)
    np.testing.assert_allclose(trace.x, (edges[:-1] + edges[1:]) / 2.0)
    np.testing.assert_allclose(trace.width, np.diff(edges))


def test_histogram_plotly_density_matches_matplotlib(
    mpl_canvas: MatplotlibCanvas, plotly_canvas: PlotlyCanvas
) -> None:
    data = [0.1, 0.2, 0.25, 0.9, 1.7]
    element = Histogram(data, bins=[0.0, 0.5, 2.0], params=HistogramParameter(density=True))
    element.render_matplotlib(mpl_canvas)
    element.render_plotly(plotly_canvas)
    heights = [patch.get_height() for patch in mpl_canvas.ax().patches]
    np.testing.assert_allclose(plotly_canvas.fig().data[0].y, heights)


def test_histogram_plotly_uneven_edges_are_kept(plotly_canvas: PlotlyCanvas) -> None:
    Histogram([0.2, 0.3, 1.5, 3.9], bins=[0.0, 1.0, 1.5, 4.0]).render_plotly(plotly_canvas)
    trace = plotly_canvas.fig().data[0]
    np.testing.assert_allclose(trace.width, [1.0, 0.5, 2.5])
    np.testing.assert_allclose(trace.y, [2, 0, 2])


def test_histogram_plotly_edge_color_has_visible_width(plotly_canvas: PlotlyCanvas) -> None:
    Histogram([1, 2, 3], bins=2, params=HistogramParameter(edge_color=BLUE)).render_plotly(
        plotly_canvas
    )
    assert plotly_canvas.fig().data[0].marker.line.width == 1.0


def test_histogram_plotly_ignores_non_finite_values(plotly_canvas: PlotlyCanvas) -> None:
    Histogram([1.0, NAN, 2.0, float("inf")], bins=2).render_plotly(plotly_canvas)
    assert float(np.sum(plotly_canvas.fig().data[0].y)) == 2.0


def test_histogram_plotly_invalid_bins_raises(plotly_canvas: PlotlyCanvas) -> None:
    with pytest.raises(ValueError):
        Histogram([1, 2, 3], bins="not_a_strategy").render_plotly(plotly_canvas)


def test_histogram_auto_bins_default(mpl_canvas: MatplotlibCanvas) -> None:
    Histogram([1, 2, 3, 4]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().patches) > 0


def test_histogram_invalid_bins_raises(mpl_canvas: MatplotlibCanvas) -> None:
    with pytest.raises(ValueError):
        Histogram([1, 2, 3], bins="not_a_strategy").render_matplotlib(mpl_canvas)


# ---------------------------------------------------------------------------
# StackedHistogram
# ---------------------------------------------------------------------------


def test_stacked_histogram_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    StackedHistogram(
        [[1, 2, 3], [2, 3, 4]],
        bins=3,
        params=StackedHistogramParameter(colors=[RED, BLUE]),
    ).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().patches) == 6


def test_stacked_histogram_plotly_barmode_stack(plotly_canvas: PlotlyCanvas) -> None:
    StackedHistogram([[1, 2], [2, 3]], bins=2).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 2
    assert plotly_canvas.fig().layout.barmode == "stack"


def test_stacked_histogram_plotly_shares_edges_across_series(
    mpl_canvas: MatplotlibCanvas, plotly_canvas: PlotlyCanvas
) -> None:
    datasets = [[1.0, 2.0, 2.0], [3.0, 4.0, 9.0]]
    element = StackedHistogram(datasets, bins=4)
    element.render_matplotlib(mpl_canvas)
    element.render_plotly(plotly_canvas)
    data = plotly_canvas.fig().data
    np.testing.assert_allclose(data[0].x, data[1].x)
    # Stacked heights equal matplotlib's cumulative bar tops.
    tops = [patch.get_y() + patch.get_height() for patch in mpl_canvas.ax().patches]
    np.testing.assert_allclose(np.add(data[0].y, data[1].y), tops[4:])


def test_stacked_histogram_plotly_uneven_category_edges(plotly_canvas: PlotlyCanvas) -> None:
    # Bar / gap / bar edges, as the class-density technique builds for categories.
    edges = [-0.4, 0.4, 0.6, 1.4]
    StackedHistogram([[0, 0, 1], [1, 1, 1]], bins=edges).render_plotly(plotly_canvas)
    data = plotly_canvas.fig().data
    np.testing.assert_allclose(data[0].x, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(data[0].y, [2, 0, 1])
    np.testing.assert_allclose(data[1].y, [0, 0, 3])


def test_stacked_histogram_single_dataset(plotly_canvas: PlotlyCanvas) -> None:
    StackedHistogram([[1, 2, 3]], bins=2).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 1


def test_stacked_histogram_colors_length_mismatch_raises(mpl_canvas: MatplotlibCanvas) -> None:
    element = StackedHistogram(
        [[1, 2], [2, 3]], bins=2, params=StackedHistogramParameter(colors=[RED])
    )
    with pytest.raises(ValueError):
        element.render_matplotlib(mpl_canvas)


# ---------------------------------------------------------------------------
# StackedHistogram weights
# ---------------------------------------------------------------------------


def test_stacked_histogram_weights_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    # Two categories (indices 0/1), two classes; per-category weights sum to 1.
    datasets = [[0, 0, 1], [0, 1, 1]]
    weights = [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]
    StackedHistogram(
        datasets,
        bins=[-0.5, 0.5, 1.5],
        params=StackedHistogramParameter(colors=[RED, BLUE]),
        weights=weights,
    ).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().patches) > 0


def test_stacked_histogram_weights_plotly_sum_weights(plotly_canvas: PlotlyCanvas) -> None:
    datasets = [[0, 1], [0, 1]]
    weights = [[0.5, 0.25], [0.5, 0.75]]
    StackedHistogram(datasets, bins=[-0.5, 0.5, 1.5], weights=weights).render_plotly(plotly_canvas)
    data = plotly_canvas.fig().data
    np.testing.assert_allclose(data[0].y, [0.5, 0.25])
    np.testing.assert_allclose(np.add(data[0].y, data[1].y), [1.0, 1.0])


def test_stacked_histogram_weights_with_strategy_bins_raises(
    mpl_canvas: MatplotlibCanvas, plotly_canvas: PlotlyCanvas
) -> None:
    element = StackedHistogram([[0, 1]], bins="auto", weights=[[1.0, 1.0]])
    with pytest.raises(TypeError):
        element.render_plotly(plotly_canvas)
    with pytest.raises(TypeError):
        element.render_matplotlib(mpl_canvas)


def test_stacked_histogram_labels_become_legend_groups(
    mpl_canvas: MatplotlibCanvas, plotly_canvas: PlotlyCanvas
) -> None:
    element = StackedHistogram([[1, 2], [2, 3]], bins=2, labels=["a", "b"])
    element.render_plotly(plotly_canvas)
    element.render_matplotlib(mpl_canvas)
    data = plotly_canvas.fig().data
    assert [(trace.name, trace.legendgroup, trace.showlegend) for trace in data] == [
        ("a", "a", True),
        ("b", "b", True),
    ]
    _, labels = mpl_canvas.ax().get_legend_handles_labels()
    assert labels == ["a", "b"]


def test_stacked_histogram_no_datasets_draws_nothing(plotly_canvas: PlotlyCanvas) -> None:
    StackedHistogram([], bins=2).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 0


def test_stacked_histogram_labels_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="labels"):
        StackedHistogram([[1, 2], [2, 3]], labels=["a"])


def test_stacked_histogram_weights_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        StackedHistogram([[0, 1], [0, 1]], weights=[[1.0], [1.0]])
