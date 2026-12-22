"""Tests for the Rug element."""

from __future__ import annotations

import pytest

from fgx.visualizing import MatplotlibPanel, PlotlyPanel, Rug


def test_rug_matplotlib(mpl_panel: MatplotlibPanel) -> None:
    Rug([0.1, 0.5, 1.2, 2.9]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 1


def test_rug_plotly(plotly_panel: PlotlyPanel) -> None:
    Rug([0.1, 0.5, 1.2]).render_plotly(plotly_panel)
    assert plotly_panel.fig().data[0].mode == "markers"


def test_rug_ticks_sit_on_the_baseline(mpl_panel: MatplotlibPanel) -> None:
    Rug([0.1, 0.5, 1.2], y=2.5).render_matplotlib(mpl_panel)
    offsets = mpl_panel.ax().collections[0].get_offsets()
    assert list(offsets[:, 1]) == [2.5, 2.5, 2.5]


def test_rug_without_samples_draws_an_empty_trace_edge_case(plotly_panel: PlotlyPanel) -> None:
    Rug([]).render_plotly(plotly_panel)
    assert len(plotly_panel.fig().data[0].x) == 0


def test_rug_unknown_style_raises(mpl_panel: MatplotlibPanel) -> None:
    with pytest.raises(KeyError):
        Rug([0.1, 0.5]).render_matplotlib(mpl_panel, {"no_such_style": 1})
