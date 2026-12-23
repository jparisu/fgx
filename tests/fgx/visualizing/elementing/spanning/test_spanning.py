"""Unit tests for area and stacked-area elements."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    Area,
    AreaBetweenCurve,
    AreaParameter,
    AreaUnderCurve,
    MatplotlibPanel,
    PlotlyPanel,
    StackedArea,
    StackedAreaParameter,
)

RED = Color.from_name("red")
BLUE = Color.from_name("blue")
NAN = float("nan")


# ---------------------------------------------------------------------------
# Area
# ---------------------------------------------------------------------------


def test_area_matplotlib_adds_collection(mpl_panel: MatplotlibPanel) -> None:
    Area([0, 1, 2], [1, 2, 1], [0, 0, 0], AreaParameter(color=RED, alpha=0.3)).render_matplotlib(
        mpl_panel
    )
    assert len(mpl_panel.ax().collections) == 1


def test_area_plotly_is_one_closed_polygon(plotly_panel: PlotlyPanel) -> None:
    Area([0, 1, 2], [1, 2, 1], [0, 0, 0], AreaParameter(color=RED)).render_plotly(plotly_panel)
    data = plotly_panel.fig().data
    assert len(data) == 1
    assert data[0].fill == "toself"
    # Along y1, back along y2, then closed on the first vertex.
    np.testing.assert_array_equal(data[0].x, [0, 1, 2, 2, 1, 0, 0])
    np.testing.assert_array_equal(data[0].y, [1, 2, 1, 0, 0, 0, 1])


def test_area_plotly_alpha_and_edge(plotly_panel: PlotlyPanel) -> None:
    params = AreaParameter(color=RED, alpha=0.5, edge_color=BLUE, edge_width=2.0)
    Area([0, 1], [1, 1], [0, 0], params).render_plotly(plotly_panel)
    trace = plotly_panel.fig().data[0]
    assert Color.from_hex(trace.fillcolor).to_rgba()[3] == pytest.approx(0.5, abs=1 / 255)
    assert trace.line.width == 2.0


def test_area_nan_is_a_gap_on_both_backends(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    area = Area([0, 1, 2, 3, 4], [1, 2, NAN, 2, 1], [0, 0, 0, 0, 0])
    area.render_matplotlib(mpl_panel)
    area.render_plotly(plotly_panel)
    # matplotlib leaves the NaN column unfilled: two polygons.
    assert len(mpl_panel.ax().collections[0].get_paths()) == 2
    xs = np.asarray(plotly_panel.fig().data[0].x, dtype=float)
    assert int(np.isnan(xs).sum()) == 1
    assert 2.0 not in xs.tolist()


def test_area_all_nan_draws_nothing_on_plotly(plotly_panel: PlotlyPanel) -> None:
    Area([0, 1], [NAN, NAN], [0, 0]).render_plotly(plotly_panel)
    assert len(plotly_panel.fig().data) == 0


def test_area_default_params(mpl_panel: MatplotlibPanel) -> None:
    Area([0, 1], [1, 1], [0, 0]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 1


def test_area_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        Area([0, 1, 2], [1, 2], [0, 0, 0])


# ---------------------------------------------------------------------------
# AreaUnderCurve / AreaBetweenCurve
# ---------------------------------------------------------------------------


def test_area_under_curve_uses_baseline(mpl_panel: MatplotlibPanel) -> None:
    area = AreaUnderCurve([0, 1, 2], [1, 2, 1], baseline=0.5)
    assert list(area.y2) == [0.5, 0.5, 0.5]
    area.render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 1


def test_area_under_curve_default_baseline() -> None:
    area = AreaUnderCurve([0, 1], [1, 2])
    assert area.baseline == 0.0
    assert list(area.y2) == [0.0, 0.0]


def test_area_between_curve_equivalent_to_area(plotly_panel: PlotlyPanel) -> None:
    AreaBetweenCurve([0, 1, 2], [2, 3, 2], [1, 1, 1]).render_plotly(plotly_panel)
    reference = plotly_panel.fig().data[0]
    Area([0, 1, 2], [2, 3, 2], [1, 1, 1]).render_plotly(plotly_panel)
    np.testing.assert_array_equal(reference.y, plotly_panel.fig().data[1].y)


def test_area_under_curve_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        AreaUnderCurve([0, 1, 2], [1, 2])


# ---------------------------------------------------------------------------
# StackedArea
# ---------------------------------------------------------------------------


def test_stacked_area_matplotlib_one_band_per_series(mpl_panel: MatplotlibPanel) -> None:
    StackedArea(
        [0, 1, 2],
        [[1, 2, 1], [2, 1, 2]],
        StackedAreaParameter(colors=[RED, BLUE], alpha=0.5),
    ).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 2


def test_stacked_area_plotly_one_polygon_per_band(plotly_panel: PlotlyPanel) -> None:
    StackedArea([0, 1, 2], [[1, 2, 1], [2, 1, 2]]).render_plotly(plotly_panel)
    data = plotly_panel.fig().data
    assert len(data) == 2
    assert all(trace.fill == "toself" for trace in data)
    # The second band spans from the first band's top (1, 2, 1) to 3 everywhere.
    np.testing.assert_array_equal(data[1].y, [3, 3, 3, 1, 2, 1, 3])


def test_stacked_area_plotly_colors_and_alpha(plotly_panel: PlotlyPanel) -> None:
    StackedArea(
        [0, 1], [[1, 1], [1, 1]], StackedAreaParameter(colors=[RED, BLUE], alpha=0.5)
    ).render_plotly(plotly_panel)
    fills = [trace.fillcolor for trace in plotly_panel.fig().data]
    assert fills == ["#ff000080", "#0000ff80"]


def test_stacked_area_nan_gap_propagates_up_the_stack(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    element = StackedArea([0, 1, 2, 3, 4], [[1, 1, NAN, 1, 1], [1, 1, 1, 1, 1]])
    element.render_matplotlib(mpl_panel)
    element.render_plotly(plotly_panel)
    # Both bands lose x = 2 (NaN is never read as zero) on both backends.
    assert [len(band.get_paths()) for band in mpl_panel.ax().collections] == [2, 2]
    for trace in plotly_panel.fig().data:
        xs = np.asarray(trace.x, dtype=float)
        assert int(np.isnan(xs).sum()) == 1 and 2.0 not in xs.tolist()


def test_stacked_area_labels_become_legend_groups(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    element = StackedArea([0, 1], [[1, 1], [1, 1]], labels=["a", "b"])
    element.render_plotly(plotly_panel)
    element.render_matplotlib(mpl_panel)
    data = plotly_panel.fig().data
    assert [(trace.name, trace.legendgroup, trace.showlegend) for trace in data] == [
        ("a", "a", True),
        ("b", "b", True),
    ]
    assert [band.get_label() for band in mpl_panel.ax().collections] == ["a", "b"]


def test_stacked_area_without_labels_hides_legend(plotly_panel: PlotlyPanel) -> None:
    StackedArea([0, 1], [[1, 1]]).render_plotly(plotly_panel)
    assert plotly_panel.fig().data[0].showlegend is False


def test_stacked_area_labels_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="labels"):
        StackedArea([0, 1], [[1, 1], [1, 1]], labels=["only one"])


def test_stacked_area_series_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        StackedArea([0, 1, 2], [[1, 2, 1], [2, 1]])


def test_stacked_area_colors_length_mismatch_raises(mpl_panel: MatplotlibPanel) -> None:
    element = StackedArea([0, 1, 2], [[1, 2, 1], [2, 1, 2]], StackedAreaParameter(colors=[RED]))
    with pytest.raises(ValueError):
        element.render_matplotlib(mpl_panel)
