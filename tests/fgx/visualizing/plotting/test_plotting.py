"""Unit tests for the derived math->visual plotters."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fgx.mathing.dataholding import Grid, HyperPlane
from fgx.mathing.distributing.parametrizing import GaussianDistribution
from fgx.mathing.randoming import RandomGenerator, set_seed
from fgx.visualizing import (
    BandPlot,
    Color,
    DistributionPlot,
    FilledLinePlot,
    GroupedDistributionPlot,
    LineCloudPlot,
    LineParameter,
    LinePlot,
    MatplotlibCanvas,
    MultiLinePlot,
    PlotlyCanvas,
    RugPlot,
    ScatterPlot,
    WeightedLinePlot,
)

_GROUPS = ["a", "b", "c"]
_SERIES = ["x", "y"]
_GROUP_DATA = [
    [[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]],
    [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]],
    [[0.3, 0.4, 0.5], [0.4, 0.5, 0.6]],
]

X = [0.0, 1.0, 2.0, 3.0]
Y = [0.0, 1.0, 0.0, 1.0]
NAN = float("nan")


# ---------------------------------------------------------------------------
# LinePlot
# ---------------------------------------------------------------------------


def test_line_plot_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    LinePlot(X, Y).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 1


def test_line_plot_plotly(plotly_canvas: PlotlyCanvas) -> None:
    LinePlot(X, Y).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].mode == "lines"


def test_line_plot_from_hyperplane(mpl_canvas: MatplotlibCanvas) -> None:
    grid = Grid({"x": np.array(X)})
    LinePlot.from_hyperplane(HyperPlane(grid, np.array(Y))).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 1


def test_line_plot_from_hyperplane_requires_1d() -> None:
    grid = Grid({"a": np.array([0.0, 1.0]), "b": np.array([0.0, 1.0])})
    with pytest.raises(ValueError):
        LinePlot.from_hyperplane(HyperPlane(grid, np.zeros((2, 2))))


# ---------------------------------------------------------------------------
# MultiLinePlot
# ---------------------------------------------------------------------------


def test_multi_line_plot_one_line_per_series(mpl_canvas: MatplotlibCanvas) -> None:
    MultiLinePlot([[0, 1, 2], [2, 1, 0], [1, 1, 1]]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 3


def test_multi_line_plot_custom_colors_plotly(plotly_canvas: PlotlyCanvas) -> None:
    MultiLinePlot(
        [[0, 1], [1, 0]], x=[0, 1], colors=[Color.from_name("red"), Color.from_name("blue")]
    ).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 2


def test_multi_line_plot_empty_raises() -> None:
    with pytest.raises(ValueError):
        MultiLinePlot([])


def test_multi_line_plot_ragged_raises() -> None:
    with pytest.raises(ValueError):
        MultiLinePlot([[0, 1, 2], [0, 1]])


# ---------------------------------------------------------------------------
# LineCloudPlot
# ---------------------------------------------------------------------------


def _cloud_series(n_lines: int, n_x: int) -> list[list[float]]:
    return [[float(i + j) for j in range(n_x)] for i in range(n_lines)]


def test_line_cloud_renders_single_collection(mpl_canvas: MatplotlibCanvas) -> None:
    LineCloudPlot(_cloud_series(50, 10)).render_matplotlib(mpl_canvas)
    # All lines share one style, so they become one efficient collection.
    assert len(mpl_canvas.ax().collections) == 1
    assert len(mpl_canvas.ax().lines) == 0


def test_line_cloud_renders_single_trace_plotly(plotly_canvas: PlotlyCanvas) -> None:
    LineCloudPlot(_cloud_series(50, 10)).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 1


def test_line_cloud_explicit_alpha_is_flat() -> None:
    plot = LineCloudPlot(_cloud_series(50, 10), alpha=0.25)
    assert plot.effective_alpha() == pytest.approx(0.25)


def test_line_cloud_adaptive_alpha_floors_for_dense_overlay() -> None:
    # Every line spans the full width -> overlap == line count -> min_alpha.
    plot = LineCloudPlot(_cloud_series(500, 20), min_alpha=0.15, alpha_factor=12.0)
    assert plot.effective_overlap() == pytest.approx(500.0)
    assert plot.effective_alpha() == pytest.approx(0.15)


def test_line_cloud_sparse_overlay_is_more_opaque_than_dense() -> None:
    n_x, n_lines, n_bands = 50, 500, 10
    dense = LineCloudPlot(_cloud_series(n_lines, n_x))  # full coverage -> floors
    # Sparse: each line only spans one of 10 disjoint bands -> ~50 overlap.
    mask = np.zeros((n_lines, n_x), dtype=bool)
    band = n_x // n_bands
    for i in range(n_lines):
        start = (i % n_bands) * band
        mask[i, start : start + band] = True
    sparse = LineCloudPlot(_cloud_series(n_lines, n_x), mask=mask.tolist())
    assert sparse.effective_overlap() < dense.effective_overlap()
    assert sparse.effective_alpha() > dense.effective_alpha()
    assert sparse.effective_alpha() <= 1.0


def test_line_cloud_mask_splits_contiguous_runs() -> None:
    # One line, mask true on two disjoint runs -> two polylines.
    mask = [[True, True, False, True, True]]
    plot = LineCloudPlot([[0.0, 1.0, 2.0, 3.0, 4.0]], mask=mask)
    assert len(plot._polylines()) == 2


def test_line_cloud_max_lines_subsamples(mpl_canvas: MatplotlibCanvas) -> None:
    plot = LineCloudPlot(_cloud_series(100, 10), max_lines=10)
    assert len(plot._polylines()) == 10


def test_line_cloud_empty_raises() -> None:
    with pytest.raises(ValueError):
        LineCloudPlot([])


def test_line_cloud_bad_x_length_raises() -> None:
    with pytest.raises(ValueError):
        LineCloudPlot(_cloud_series(3, 5), x=[0.0, 1.0])


def test_line_cloud_bad_mask_shape_raises() -> None:
    with pytest.raises(ValueError):
        LineCloudPlot(_cloud_series(3, 5), mask=[[True, False]])


def test_line_cloud_ragged_series_raises() -> None:
    with pytest.raises(ValueError, match="rectangular"):
        LineCloudPlot([[0.0, 1.0], [0.0]])


def test_line_cloud_nan_splits_curve_and_is_not_counted() -> None:
    plot = LineCloudPlot([[0.0, 1.0, NAN, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
    assert len(plot._polylines()) == 3
    # Column 2 is covered by one drawable line only.
    assert plot.effective_overlap() == pytest.approx((2 + 2 + 1 + 2 + 2) / 5)


def test_line_cloud_widths_single_collection_per_segment_widths(
    mpl_canvas: MatplotlibCanvas,
) -> None:
    widths = [[1.0, 3.0, 1.0], [2.0, 2.0, 2.0]]
    LineCloudPlot([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], widths=widths).render_matplotlib(mpl_canvas)
    collection = mpl_canvas.ax().collections[0]
    assert len(mpl_canvas.ax().collections) == 1
    # Each segment takes the mean width of its two end points.
    assert np.asarray(collection.get_linewidths()).tolist() == [2.0, 2.0, 2.0, 2.0]


def test_line_cloud_widths_bounded_plotly_traces(plotly_canvas: PlotlyCanvas) -> None:
    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 100)
    centers = rng.uniform(0.0, 1.0, 731)
    weights = np.exp(-0.5 * ((x[None, :] - centers[:, None]) / 0.1) ** 2)
    curves = np.sin(6 * x)[None, :] + rng.normal(0.0, 0.3, (731, 1))
    LineCloudPlot(
        curves, x=x, mask=weights >= 0.05, alpha=0.15, widths=0.2 + 2.5 * weights
    ).render_plotly(plotly_canvas)
    assert 1 < len(plotly_canvas.fig().data) <= 16


def test_line_cloud_widths_follow_mask_runs(mpl_canvas: MatplotlibCanvas) -> None:
    # A cyclic-style mask (true at both ends) must not bridge the masked middle.
    mask = [[True, True, False, False, True, True]]
    plot = LineCloudPlot(
        [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]], mask=mask, widths=[[1.0, 1.0, 9.0, 9.0, 2.0, 2.0]]
    )
    plot.render_matplotlib(mpl_canvas)
    segments = mpl_canvas.ax().collections[0].get_segments()
    assert [segment[:, 0].tolist() for segment in segments] == [[0.0, 1.0], [4.0, 5.0]]


def test_line_cloud_bad_widths_shape_raises() -> None:
    with pytest.raises(ValueError, match="widths"):
        LineCloudPlot(_cloud_series(3, 5), widths=[[1.0] * 5])


# ---------------------------------------------------------------------------
# FilledLinePlot
# ---------------------------------------------------------------------------


def test_filled_line_plot_draws_line_and_fill(mpl_canvas: MatplotlibCanvas) -> None:
    FilledLinePlot(
        [0.0, 1.0, 2.0, 3.0],
        [0.0, 1.0, 0.5, 0.0],
        fill_alpha=0.3,
        params=LineParameter(color=Color.from_name("black")),
    ).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 1  # the line on top
    # the shaded area under the curve (a filled polygon collection)
    assert len(mpl_canvas.ax().collections) + len(mpl_canvas.ax().patches) >= 1


def test_filled_line_plot_plotly(plotly_canvas: PlotlyCanvas) -> None:
    FilledLinePlot([0.0, 1.0, 2.0], [0.0, 1.0, 0.0]).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) >= 1


# ---------------------------------------------------------------------------
# WeightedLinePlot
# ---------------------------------------------------------------------------


def test_weighted_line_opacity_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    WeightedLinePlot(X, Y, [0.1, 0.5, 0.9, 1.0], mode="opacity").render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_weighted_line_width_per_segment(mpl_canvas: MatplotlibCanvas) -> None:
    WeightedLinePlot(X, Y, [1.0, 2.0, 3.0], mode="width").render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_weighted_line_unknown_mode_raises() -> None:
    with pytest.raises(ValueError):
        WeightedLinePlot(X, Y, [0.1, 0.5, 0.9, 1.0], mode="bogus")


def test_weighted_line_bad_weight_length_raises() -> None:
    with pytest.raises(ValueError):
        WeightedLinePlot(X, Y, [0.1, 0.5])


# ---------------------------------------------------------------------------
# BandPlot
# ---------------------------------------------------------------------------


def test_band_plot_area_and_center(mpl_canvas: MatplotlibCanvas) -> None:
    BandPlot(X, [0, 0, 0, 0], [1, 2, 1, 2], center=Y).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1  # the area band
    assert len(mpl_canvas.ax().lines) == 1  # the center curve


def test_band_plot_no_center_plotly(plotly_canvas: PlotlyCanvas) -> None:
    BandPlot(X, [0, 0, 0, 0], [1, 2, 1, 2]).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 1  # the area is one closed polygon
    assert plotly_canvas.fig().data[0].fill == "toself"


def test_band_plot_nan_band_is_a_gap(
    mpl_canvas: MatplotlibCanvas, plotly_canvas: PlotlyCanvas
) -> None:
    band = BandPlot(X, [0, NAN, 0, 0], [1, NAN, 1, 2], center=[0.5, NAN, 0.5, 1.0])
    band.render_matplotlib(mpl_canvas)
    band.render_plotly(plotly_canvas)
    paths = mpl_canvas.ax().collections[0].get_paths()
    assert all(1.0 not in path.vertices[:, 0].tolist() for path in paths)
    assert 1.0 not in np.asarray(plotly_canvas.fig().data[0].x, dtype=float).tolist()


# ---------------------------------------------------------------------------
# DistributionPlot
# ---------------------------------------------------------------------------


def test_distribution_histogram(mpl_canvas: MatplotlibCanvas) -> None:
    DistributionPlot([1, 2, 2, 3, 3, 3], kind="histogram", bins=3).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().patches) == 3


def test_distribution_density_from_distribution_plotly(plotly_canvas: PlotlyCanvas) -> None:
    dist = GaussianDistribution(mean=0.0, variance=1.0)
    DistributionPlot.from_distribution(dist, kind="density").render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) >= 1


def test_distribution_unknown_kind_raises() -> None:
    with pytest.raises(ValueError):
        DistributionPlot([1, 2, 3], kind="bogus")


def _sampled_histogram_heights(rng: RandomGenerator | int | None) -> list[float]:
    """Render a sampled histogram of N(0, 1) and return its bar heights."""
    fig, ax = plt.subplots()
    try:
        canvas = MatplotlibCanvas(ax)
        dist = GaussianDistribution(mean=0.0, variance=1.0)
        DistributionPlot.from_distribution(
            dist, kind="histogram", rng=rng, n_samples=200, bins=[-10.0, 0.0, 10.0]
        ).render_matplotlib(canvas)
        return [float(patch.get_height()) for patch in canvas.ax().patches]
    finally:
        plt.close(fig)


def test_distribution_sampled_kind_uses_default_rng_when_none() -> None:
    set_seed(7)
    first = _sampled_histogram_heights(None)
    set_seed(7)
    second = _sampled_histogram_heights(None)
    assert first == second
    assert sum(first) == 200


def test_distribution_sampled_kind_accepts_int_seed_and_generator() -> None:
    from_int = _sampled_histogram_heights(3)
    from_generator = _sampled_histogram_heights(RandomGenerator(3))
    assert from_int == from_generator
    assert sum(from_int) == 200


def test_distribution_sampled_kind_box_with_single_sample(mpl_canvas: MatplotlibCanvas) -> None:
    dist = GaussianDistribution(mean=0.0, variance=1.0)
    DistributionPlot.from_distribution(dist, kind="box", rng=1, n_samples=1).render_matplotlib(
        mpl_canvas
    )
    assert len(mpl_canvas.ax().get_lines()) > 0


def test_distribution_sampled_kind_rejects_invalid_rng() -> None:
    dist = GaussianDistribution(mean=0.0, variance=1.0)
    with pytest.raises(TypeError):
        DistributionPlot.from_distribution(dist, kind="histogram", rng="seed")  # type: ignore[arg-type]


def test_distribution_from_distribution_unknown_kind_raises() -> None:
    dist = GaussianDistribution(mean=0.0, variance=1.0)
    with pytest.raises(ValueError):
        DistributionPlot.from_distribution(dist, kind="bogus", rng=1)


# ---------------------------------------------------------------------------
# RugPlot / ScatterPlot
# ---------------------------------------------------------------------------


def test_rug_plot_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    RugPlot([0.1, 0.5, 1.2, 2.9]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_rug_plot_plotly(plotly_canvas: PlotlyCanvas) -> None:
    RugPlot([0.1, 0.5, 1.2]).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].mode == "markers"


def test_scatter_plot_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    ScatterPlot(X, Y).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_scatter_plot_from_hyperplanes(mpl_canvas: MatplotlibCanvas) -> None:
    grid = Grid({"i": np.array([0.0, 1.0, 2.0, 3.0])})
    xhp = HyperPlane(grid, np.array(X))
    yhp = HyperPlane(grid, np.array(Y))
    ScatterPlot.from_hyperplanes(xhp, yhp).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


# ---------------------------------------------------------------------------
# GroupedDistributionPlot
# ---------------------------------------------------------------------------


def test_grouped_violin_matplotlib_sets_group_ticks(mpl_canvas: MatplotlibCanvas) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="violin").render_matplotlib(
        mpl_canvas
    )
    labels = [t.get_text() for t in mpl_canvas.ax().get_xticklabels()]
    assert labels == _GROUPS
    assert len(mpl_canvas.ax().collections) > 0


def test_grouped_box_matplotlib_renders(mpl_canvas: MatplotlibCanvas) -> None:
    GroupedDistributionPlot(
        _GROUPS,
        _SERIES,
        _GROUP_DATA,
        kind="box",
        colors=[Color.from_name("red"), Color.from_name("blue")],
    ).render_matplotlib(mpl_canvas)
    labels = [t.get_text() for t in mpl_canvas.ax().get_xticklabels()]
    assert labels == _GROUPS


def test_grouped_violin_plotly_one_trace_per_series(plotly_canvas: PlotlyCanvas) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="violin").render_plotly(
        plotly_canvas
    )
    assert len(plotly_canvas.fig().data) == len(_SERIES)
    assert plotly_canvas.fig().layout.violinmode == "group"


def test_grouped_box_plotly_group_mode(plotly_canvas: PlotlyCanvas) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="box").render_plotly(plotly_canvas)
    assert plotly_canvas.fig().layout.boxmode == "group"


def test_grouped_plotly_uses_numeric_positions_and_group_ticks(
    plotly_canvas: PlotlyCanvas,
) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="violin").render_plotly(
        plotly_canvas
    )
    figure = plotly_canvas.fig()
    # As on matplotlib, group i sits at x = i and the ticks show the group labels.
    assert sorted(set(figure.data[0].x)) == [0.0, 1.0, 2.0]
    assert list(figure.layout.xaxis.tickvals) == [0, 1, 2]
    assert list(figure.layout.xaxis.ticktext) == _GROUPS


def test_grouped_plotly_series_are_legend_groups_in_series_color(
    plotly_canvas: PlotlyCanvas,
) -> None:
    colors = [Color.from_name("red"), Color.from_name("blue")]
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, colors=colors).render_plotly(
        plotly_canvas
    )
    data = plotly_canvas.fig().data
    assert [(trace.legendgroup, trace.showlegend) for trace in data] == [("x", True), ("y", True)]
    assert [trace.line.color for trace in data] == ["rgb(255, 0, 0)", "rgb(0, 0, 255)"]


def test_grouped_plotly_violins_end_at_data_extrema(plotly_canvas: PlotlyCanvas) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA).render_plotly(plotly_canvas)
    assert all(trace.spanmode == "hard" for trace in plotly_canvas.fig().data)


def test_grouped_plotly_without_legend(plotly_canvas: PlotlyCanvas) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, legend=False).render_plotly(
        plotly_canvas
    )
    assert all(trace.showlegend is False for trace in plotly_canvas.fig().data)


def test_grouped_skips_empty_cell(mpl_canvas: MatplotlibCanvas) -> None:
    data = [[[], [0.5, 0.6]], [[0.1, 0.2], [0.3, 0.4]], [[0.2, 0.3], [0.4, 0.5]]]
    GroupedDistributionPlot(_GROUPS, _SERIES, data, kind="violin").render_matplotlib(mpl_canvas)
    labels = [t.get_text() for t in mpl_canvas.ax().get_xticklabels()]
    assert labels == _GROUPS


def test_grouped_unknown_kind_raises() -> None:
    with pytest.raises(ValueError):
        GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="swarm")


def test_grouped_wrong_shape_raises() -> None:
    with pytest.raises(ValueError):
        GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA[:1], kind="violin")


def test_grouped_binary_weights_keep_weighted_subset() -> None:
    data = [[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6]], [[0.7, 0.8], [0.9, 1.0]], [[0.2], [0.3]]]
    weights = [[[1.0, 0.0, 1.0, 0.0], [1.0, 1.0]], [[0.0, 1.0], [1.0, 1.0]], [[1.0], [1.0]]]
    plot = GroupedDistributionPlot(_GROUPS, _SERIES, data, weights=weights)
    assert plot.data[0][0] == [0.1, 0.3]
    assert plot.data[0][1] == [0.5, 0.6]
    assert plot.data[1][0] == [0.8]


def test_grouped_smooth_weights_favor_heavy_samples(mpl_canvas: MatplotlibCanvas) -> None:
    samples = [0.0, 1.0, 2.0, 3.0]
    data = [[samples, samples]] * 3
    weights = [[[9.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]] * 3
    plot = GroupedDistributionPlot(_GROUPS, _SERIES, data, weights=weights)
    assert np.mean(plot.data[0][0]) < np.mean(plot.data[0][1])
    assert plot.data[0][1] == samples
    plot.render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) > 0


def test_grouped_zero_weights_give_empty_cell(mpl_canvas: MatplotlibCanvas) -> None:
    weights = [[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]] + [[[1.0] * 3, [1.0] * 3]] * 2
    data = [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]] * 3
    plot = GroupedDistributionPlot(_GROUPS, _SERIES, data, weights=weights)
    assert plot.data[0][0] == []
    plot.render_matplotlib(mpl_canvas)
    assert [t.get_text() for t in mpl_canvas.ax().get_xticklabels()] == _GROUPS


@pytest.mark.parametrize(
    "weights",
    [
        [[[1.0, 1.0], [1.0, 1.0]]] * 3,
        [[[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]] * 3,
        [[[np.nan, 1.0, 1.0], [1.0, 1.0, 1.0]]] * 3,
        [[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]] * 2,
    ],
)
def test_grouped_invalid_weights_raise(weights: list[list[list[float]]]) -> None:
    data = [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]] * 3
    with pytest.raises(ValueError):
        GroupedDistributionPlot(_GROUPS, _SERIES, data, weights=weights)
