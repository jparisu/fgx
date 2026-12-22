"""Tests for the LineCloud element."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing import LineCloud, MatplotlibPanel, PlotlyPanel

NAN = float("nan")


def _cloud_series(n_lines: int, n_x: int) -> list[list[float]]:
    return [[float(i + j) for j in range(n_x)] for i in range(n_lines)]


def test_line_cloud_renders_single_collection(mpl_panel: MatplotlibPanel) -> None:
    LineCloud(_cloud_series(50, 10)).render_matplotlib(mpl_panel)
    # All lines share one style, so they become one efficient collection.
    assert len(mpl_panel.ax().collections) == 1
    assert len(mpl_panel.ax().lines) == 0


def test_line_cloud_renders_single_trace_plotly(plotly_panel: PlotlyPanel) -> None:
    LineCloud(_cloud_series(50, 10)).render_plotly(plotly_panel)
    assert len(plotly_panel.fig().data) == 1


def test_line_cloud_explicit_alpha_is_flat() -> None:
    plot = LineCloud(_cloud_series(50, 10), alpha=0.25)
    assert plot.effective_alpha() == pytest.approx(0.25)


def test_line_cloud_adaptive_alpha_floors_for_dense_overlay() -> None:
    # Every line spans the full width -> overlap == line count -> min_alpha.
    plot = LineCloud(_cloud_series(500, 20), min_alpha=0.15, alpha_factor=12.0)
    assert plot.effective_overlap() == pytest.approx(500.0)
    assert plot.effective_alpha() == pytest.approx(0.15)


def test_line_cloud_sparse_overlay_is_more_opaque_than_dense() -> None:
    n_x, n_lines, n_bands = 50, 500, 10
    dense = LineCloud(_cloud_series(n_lines, n_x))  # full coverage -> floors
    # Sparse: each line only spans one of 10 disjoint bands -> ~50 overlap.
    mask = np.zeros((n_lines, n_x), dtype=bool)
    band = n_x // n_bands
    for i in range(n_lines):
        start = (i % n_bands) * band
        mask[i, start : start + band] = True
    sparse = LineCloud(_cloud_series(n_lines, n_x), mask=mask.tolist())
    assert sparse.effective_overlap() < dense.effective_overlap()
    assert sparse.effective_alpha() > dense.effective_alpha()
    assert sparse.effective_alpha() <= 1.0


def test_line_cloud_drops_a_lone_point_without_point_spans() -> None:
    plot = LineCloud([[0.0, 1.0, 2.0]], mask=[[True, False, True]])
    assert plot._polylines() == []


def test_line_cloud_point_spans_draw_a_lone_point_flat(mpl_panel: MatplotlibPanel) -> None:
    spans = [[-0.5, 0.5], [0.5, 1.5], [1.5, 2.5]]
    plot = LineCloud([[4.0, 5.0, 6.0]], mask=[[True, False, True]], point_spans=spans)
    assert plot._polylines() == [([-0.5, 0.5], [4.0, 4.0]), ([1.5, 2.5], [6.0, 6.0])]
    plot.render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections[0].get_segments()) == 2


def test_line_cloud_point_spans_keep_longer_runs_and_widths(mpl_panel: MatplotlibPanel) -> None:
    spans = [[0.0, 1.0]] * 4
    widths = [[1.0, 3.0, 2.0, 5.0]]
    plot = LineCloud(
        [[0.0, 1.0, 2.0, 3.0]],
        mask=[[True, True, False, True]],
        widths=widths,
        point_spans=spans,
    )
    assert plot._polylines() == [([0.0, 1.0], [0.0, 1.0]), ([0.0, 1.0], [3.0, 3.0])]
    plot.render_matplotlib(mpl_panel)
    drawn = sorted(float(w) for c in mpl_panel.ax().collections for w in c.get_linewidths())
    assert drawn == [2.0, 5.0]


@pytest.mark.parametrize(
    "spans",
    [[[0.0, 1.0]], [[0.0, 1.0], [2.0, 1.0]], [[0.0, NAN], [0.0, 1.0]], [0.0, 1.0]],
)
def test_line_cloud_rejects_bad_point_spans(spans: list) -> None:
    with pytest.raises(ValueError, match="point_spans"):
        LineCloud([[0.0, 1.0]], point_spans=spans)


def test_line_cloud_mask_splits_contiguous_runs() -> None:
    # One line, mask true on two disjoint runs -> two polylines.
    mask = [[True, True, False, True, True]]
    plot = LineCloud([[0.0, 1.0, 2.0, 3.0, 4.0]], mask=mask)
    assert len(plot._polylines()) == 2


def test_line_cloud_max_lines_subsamples(mpl_panel: MatplotlibPanel) -> None:
    plot = LineCloud(_cloud_series(100, 10), max_lines=10)
    assert len(plot._polylines()) == 10


def test_line_cloud_empty_raises() -> None:
    with pytest.raises(ValueError):
        LineCloud([])


def test_line_cloud_bad_x_length_raises() -> None:
    with pytest.raises(ValueError):
        LineCloud(_cloud_series(3, 5), x=[0.0, 1.0])


def test_line_cloud_bad_mask_shape_raises() -> None:
    with pytest.raises(ValueError):
        LineCloud(_cloud_series(3, 5), mask=[[True, False]])


def test_line_cloud_ragged_series_raises() -> None:
    with pytest.raises(ValueError, match="rectangular"):
        LineCloud([[0.0, 1.0], [0.0]])


def test_line_cloud_nan_splits_curve_and_is_not_counted() -> None:
    plot = LineCloud([[0.0, 1.0, NAN, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
    assert len(plot._polylines()) == 3
    # Column 2 is covered by one drawable line only.
    assert plot.effective_overlap() == pytest.approx((2 + 2 + 1 + 2 + 2) / 5)


def test_line_cloud_widths_single_collection_per_segment_widths(
    mpl_panel: MatplotlibPanel,
) -> None:
    widths = [[1.0, 3.0, 1.0], [2.0, 2.0, 2.0]]
    LineCloud([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], widths=widths).render_matplotlib(mpl_panel)
    collection = mpl_panel.ax().collections[0]
    assert len(mpl_panel.ax().collections) == 1
    # Each segment takes the mean width of its two end points.
    assert np.asarray(collection.get_linewidths()).tolist() == [2.0, 2.0, 2.0, 2.0]


def test_line_cloud_widths_bounded_plotly_traces(plotly_panel: PlotlyPanel) -> None:
    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 100)
    centers = rng.uniform(0.0, 1.0, 731)
    weights = np.exp(-0.5 * ((x[None, :] - centers[:, None]) / 0.1) ** 2)
    curves = np.sin(6 * x)[None, :] + rng.normal(0.0, 0.3, (731, 1))
    LineCloud(
        curves, x=x, mask=weights >= 0.05, alpha=0.15, widths=0.2 + 2.5 * weights
    ).render_plotly(plotly_panel)
    assert 1 < len(plotly_panel.fig().data) <= 16


def test_line_cloud_widths_follow_mask_runs(mpl_panel: MatplotlibPanel) -> None:
    # A cyclic-style mask (true at both ends) must not bridge the masked middle.
    mask = [[True, True, False, False, True, True]]
    plot = LineCloud(
        [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]], mask=mask, widths=[[1.0, 1.0, 9.0, 9.0, 2.0, 2.0]]
    )
    plot.render_matplotlib(mpl_panel)
    segments = mpl_panel.ax().collections[0].get_segments()
    assert [segment[:, 0].tolist() for segment in segments] == [[0.0, 1.0], [4.0, 5.0]]


def test_line_cloud_bad_widths_shape_raises() -> None:
    with pytest.raises(ValueError, match="widths"):
        LineCloud(_cloud_series(3, 5), widths=[[1.0] * 5])
