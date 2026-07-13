"""Unit tests for histogram and stacked-histogram elements."""

from __future__ import annotations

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


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------


def test_histogram_matplotlib_adds_patches(mpl_canvas: MatplotlibCanvas) -> None:
    Histogram([1, 2, 2, 3, 3, 3], bins=3, params=HistogramParameter(color=RED)).render_matplotlib(
        mpl_canvas
    )
    assert len(mpl_canvas.ax().patches) == 3


def test_histogram_plotly_density_sets_histnorm(plotly_canvas: PlotlyCanvas) -> None:
    Histogram([1, 2, 3], bins=3, params=HistogramParameter(density=True)).render_plotly(
        plotly_canvas
    )
    trace = plotly_canvas.fig().data[0]
    assert trace.histnorm == "probability density"
    assert trace.nbinsx == 3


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


def test_stacked_histogram_weights_plotly_sets_histfunc(plotly_canvas: PlotlyCanvas) -> None:
    datasets = [[0, 1], [0, 1]]
    weights = [[0.5, 0.5], [0.5, 0.5]]
    StackedHistogram(datasets, bins=2, weights=weights).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].histfunc == "sum"


def test_stacked_histogram_weights_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        StackedHistogram([[0, 1], [0, 1]], weights=[[1.0], [1.0]])
