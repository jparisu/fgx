"""Tests for the layers of one locality: points, ICE curves, mean and band."""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import to_rgba

from fgx.coring import ExplanationContext
from fgx.explaining.layering import BandLayer, IceLayer, MeanLayer, PointsLayer
from fgx.visualizing import MatplotlibPanel, PlotlyPanel


def _collections(panel: MatplotlibPanel, kind: type) -> list:
    return [item for item in panel.ax().collections if isinstance(item, kind)]


# ---------------------------------------------------------------------------
# PointsLayer
# ---------------------------------------------------------------------------


def test_points_layer_draws_every_row(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    PointsLayer().draw(regression, mpl_panel)
    points = _collections(mpl_panel, PathCollection)
    assert len(points) == 1
    assert len(points[0].get_offsets()) == 40


def test_points_layer_colors_a_classifier_by_predicted_class(
    classification: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    PointsLayer().draw(classification, mpl_panel, class_selector="high")
    colors = {tuple(color) for color in _collections(mpl_panel, PathCollection)[0].get_facecolors()}
    assert len(colors) == 3
    heights = _collections(mpl_panel, PathCollection)[0].get_offsets()[:, 1]
    assert heights.max() == pytest.approx(1.0)  # the probability of "high"


def test_points_layer_puts_categories_at_their_positions_edge_case(
    categorical_regression: ExplanationContext, plotly_panel: PlotlyPanel
) -> None:
    PointsLayer({"color": "red"}).draw(categorical_regression, plotly_panel)
    assert sorted(set(plotly_panel.fig().data[0].x)) == [0.0, 1.0, 2.0]


def test_points_layer_rejects_an_unknown_class(
    classification: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="not a class"):
        PointsLayer().draw(classification, mpl_panel, class_selector="none")


# ---------------------------------------------------------------------------
# IceLayer
# ---------------------------------------------------------------------------


def test_ice_layer_draws_one_bundle_of_curves(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    IceLayer("uniform").draw(regression, mpl_panel)
    bundles = _collections(mpl_panel, LineCollection)
    assert len(bundles) == 1
    assert len(bundles[0].get_segments()) == 40


def test_ice_layer_kernel_widths_follow_the_weights(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    IceLayer("kernel", {"min_width": 0.5, "max_width": 4.5}).draw(regression, mpl_panel)
    widths = _collections(mpl_panel, LineCollection)[0].get_linewidths()
    assert min(widths) >= 0.5
    assert max(widths) <= 4.5
    assert len(set(np.round(widths, 6))) > 1


def test_ice_layer_keeps_at_most_max_lines_edge_case(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    IceLayer("uniform", {"max_lines": 5}).draw(regression, mpl_panel)
    assert len(_collections(mpl_panel, LineCollection)[0].get_segments()) == 5


def test_ice_layer_rejects_an_unknown_mode_and_locality(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="mode"):
        IceLayer("uniform", {"mode": "bold"}).draw(regression, mpl_panel)
    with pytest.raises(KeyError):
        IceLayer("missing").draw(regression, mpl_panel)


# ---------------------------------------------------------------------------
# MeanLayer
# ---------------------------------------------------------------------------


def test_mean_layer_uniform_draws_one_navy_line(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    MeanLayer("uniform").draw(regression, mpl_panel)
    lines = mpl_panel.ax().lines
    assert len(lines) == 1
    assert to_rgba(lines[0].get_color()) == to_rgba("navy")


def test_mean_layer_kernel_width_follows_the_reliability(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    MeanLayer("kernel").draw(regression, mpl_panel)
    widths = _collections(mpl_panel, LineCollection)[0].get_linewidths()
    assert max(widths) <= 0.4 + 2.5
    assert len(set(np.round(widths, 6))) > 1


def test_mean_layer_marginal_is_cut_per_bin(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    MeanLayer("marginal").draw(regression, mpl_panel)
    assert len(mpl_panel.ax().lines) + len(_collections(mpl_panel, LineCollection)) >= 1
    assert MeanLayer("marginal").style()["segmented"] is True


def test_mean_layer_draws_a_one_point_bin_flat_without_a_marker(
    month: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    MeanLayer("marginal").draw(month, mpl_panel)
    xs = np.concatenate([line.get_xdata() for line in mpl_panel.ax().lines])
    assert np.nanmin(xs) == 0.5 and np.nanmax(xs) == 12.5
    assert not _collections(mpl_panel, PathCollection)


def test_ice_layer_draws_one_point_m_ice_bins_flat(
    month: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    IceLayer("marginal").draw(month, mpl_panel)
    segments = _collections(mpl_panel, LineCollection)[0].get_segments()
    assert len(segments) == 48
    for segment in segments:
        assert segment[1, 0] - segment[0, 0] == pytest.approx(1.0)
        assert segment[0, 1] == segment[1, 1]


def test_mean_layer_marks_every_category_edge_case(
    categorical_regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    MeanLayer("uniform").draw(categorical_regression, mpl_panel)
    markers = _collections(mpl_panel, PathCollection)
    assert len(markers[0].get_offsets()) == 3


def test_mean_layer_categorical_markers_can_be_turned_off(
    categorical_regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    MeanLayer("uniform", {"categorical_markers": False}).draw(categorical_regression, mpl_panel)
    assert _collections(mpl_panel, PathCollection) == []


def test_mean_layer_rejects_a_missing_locality(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(KeyError):
        MeanLayer("missing").draw(regression, mpl_panel)


# ---------------------------------------------------------------------------
# BandLayer
# ---------------------------------------------------------------------------


def test_band_layer_draws_an_outer_and_an_inner_band(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    BandLayer("kernel").draw(regression, mpl_panel)
    bands = _collections(mpl_panel, PolyCollection)
    assert len(bands) == 2
    assert bands[0].get_alpha() == pytest.approx(0.125)
    assert bands[1].get_alpha() == pytest.approx(0.25)


def test_band_layer_minmax_mode_on_plotly(
    regression: ExplanationContext, plotly_panel: PlotlyPanel
) -> None:
    BandLayer("uniform", {"mode": "minmax"}).draw(regression, plotly_panel)
    assert len(plotly_panel.fig().data) >= 2


def test_band_layer_marginal_is_brown_edge_case() -> None:
    assert BandLayer("marginal").style()["color"] == "burlywood"
    assert BandLayer("custom").style()["color"] == "lightgrey"


def test_band_layer_rejects_an_unknown_mode(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="mode"):
        BandLayer("uniform", {"mode": "quantile"}).draw(regression, mpl_panel)
