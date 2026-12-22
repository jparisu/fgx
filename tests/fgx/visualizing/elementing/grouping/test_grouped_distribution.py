"""Tests for the GroupedDistribution element."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing import Color, GroupedDistribution, MatplotlibPanel, PlotlyPanel

_GROUPS = ["a", "b", "c"]
_SERIES = ["x", "y"]
_GROUP_DATA = [
    [[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]],
    [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]],
    [[0.3, 0.4, 0.5], [0.4, 0.5, 0.6]],
]


def test_grouped_violin_matplotlib_sets_group_ticks(mpl_panel: MatplotlibPanel) -> None:
    GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA, kind="violin").render_matplotlib(mpl_panel)
    labels = [t.get_text() for t in mpl_panel.ax().get_xticklabels()]
    assert labels == _GROUPS
    assert len(mpl_panel.ax().collections) > 0


def test_grouped_box_matplotlib_renders(mpl_panel: MatplotlibPanel) -> None:
    GroupedDistribution(
        _GROUPS,
        _SERIES,
        _GROUP_DATA,
        kind="box",
        colors=[Color.from_name("red"), Color.from_name("blue")],
    ).render_matplotlib(mpl_panel)
    labels = [t.get_text() for t in mpl_panel.ax().get_xticklabels()]
    assert labels == _GROUPS


def test_grouped_violin_plotly_one_trace_per_series(plotly_panel: PlotlyPanel) -> None:
    GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA, kind="violin").render_plotly(plotly_panel)
    assert len(plotly_panel.fig().data) == len(_SERIES)
    assert plotly_panel.fig().layout.violinmode == "group"


def test_grouped_box_plotly_group_mode(plotly_panel: PlotlyPanel) -> None:
    GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA, kind="box").render_plotly(plotly_panel)
    assert plotly_panel.fig().layout.boxmode == "group"


def test_grouped_plotly_uses_numeric_positions_and_group_ticks(
    plotly_panel: PlotlyPanel,
) -> None:
    GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA, kind="violin").render_plotly(plotly_panel)
    figure = plotly_panel.fig()
    # As on matplotlib, group i sits at x = i and the ticks show the group labels.
    assert sorted(set(figure.data[0].x)) == [0.0, 1.0, 2.0]
    assert list(figure.layout.xaxis.tickvals) == [0, 1, 2]
    assert list(figure.layout.xaxis.ticktext) == _GROUPS


def test_grouped_plotly_series_are_legend_groups_in_series_color(
    plotly_panel: PlotlyPanel,
) -> None:
    colors = [Color.from_name("red"), Color.from_name("blue")]
    GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA, colors=colors).render_plotly(plotly_panel)
    data = plotly_panel.fig().data
    assert [(trace.legendgroup, trace.showlegend) for trace in data] == [("x", True), ("y", True)]
    assert [trace.line.color for trace in data] == ["rgb(255, 0, 0)", "rgb(0, 0, 255)"]


def test_grouped_plotly_violins_end_at_data_extrema(plotly_panel: PlotlyPanel) -> None:
    GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA).render_plotly(plotly_panel)
    assert all(trace.spanmode == "hard" for trace in plotly_panel.fig().data)


def test_grouped_plotly_without_legend(plotly_panel: PlotlyPanel) -> None:
    GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA, legend=False).render_plotly(plotly_panel)
    assert all(trace.showlegend is False for trace in plotly_panel.fig().data)


def test_grouped_skips_empty_cell(mpl_panel: MatplotlibPanel) -> None:
    data = [[[], [0.5, 0.6]], [[0.1, 0.2], [0.3, 0.4]], [[0.2, 0.3], [0.4, 0.5]]]
    GroupedDistribution(_GROUPS, _SERIES, data, kind="violin").render_matplotlib(mpl_panel)
    labels = [t.get_text() for t in mpl_panel.ax().get_xticklabels()]
    assert labels == _GROUPS


def test_grouped_unknown_kind_raises() -> None:
    with pytest.raises(ValueError):
        GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA, kind="swarm")


def test_grouped_wrong_shape_raises() -> None:
    with pytest.raises(ValueError):
        GroupedDistribution(_GROUPS, _SERIES, _GROUP_DATA[:1], kind="violin")


def test_grouped_binary_weights_keep_weighted_subset() -> None:
    data = [[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6]], [[0.7, 0.8], [0.9, 1.0]], [[0.2], [0.3]]]
    weights = [[[1.0, 0.0, 1.0, 0.0], [1.0, 1.0]], [[0.0, 1.0], [1.0, 1.0]], [[1.0], [1.0]]]
    plot = GroupedDistribution(_GROUPS, _SERIES, data, weights=weights)
    assert plot.data[0][0] == [0.1, 0.3]
    assert plot.data[0][1] == [0.5, 0.6]
    assert plot.data[1][0] == [0.8]


def test_grouped_smooth_weights_favor_heavy_samples(mpl_panel: MatplotlibPanel) -> None:
    samples = [0.0, 1.0, 2.0, 3.0]
    data = [[samples, samples]] * 3
    weights = [[[9.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]] * 3
    plot = GroupedDistribution(_GROUPS, _SERIES, data, weights=weights)
    assert np.mean(plot.data[0][0]) < np.mean(plot.data[0][1])
    assert plot.data[0][1] == samples
    plot.render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) > 0


def test_grouped_zero_weights_give_empty_cell(mpl_panel: MatplotlibPanel) -> None:
    weights = [[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]] + [[[1.0] * 3, [1.0] * 3]] * 2
    data = [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]] * 3
    plot = GroupedDistribution(_GROUPS, _SERIES, data, weights=weights)
    assert plot.data[0][0] == []
    plot.render_matplotlib(mpl_panel)
    assert [t.get_text() for t in mpl_panel.ax().get_xticklabels()] == _GROUPS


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
        GroupedDistribution(_GROUPS, _SERIES, data, weights=weights)
