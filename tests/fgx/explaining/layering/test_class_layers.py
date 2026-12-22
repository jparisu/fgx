"""Tests for the layers that draw every class: stacks, densities and distributions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.collections import PolyCollection

from fgx.coring import ExplanationContext
from fgx.explaining.layering import ClassDensityLayer, ClassDistributionLayer, ClassStackLayer
from fgx.visualizing import MatplotlibPanel, PlotlyPanel

IslandFactory = Callable[[float], ExplanationContext]


# ---------------------------------------------------------------------------
# ClassStackLayer
# ---------------------------------------------------------------------------


def test_class_stack_labels_one_area_per_class(
    classification: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    ClassStackLayer("kernel").draw(classification, mpl_panel)
    _, labels = mpl_panel.ax().get_legend_handles_labels()
    assert labels == ["low", "mid", "high"]


def test_class_stack_draws_dashed_boundary_lines(
    classification: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    ClassStackLayer("uniform", {"show_boundary_std": True}).draw(classification, mpl_panel)
    dashed = [line for line in mpl_panel.ax().lines if line.get_linestyle() == "--"]
    assert len(dashed) == 2 * (3 - 1)


def test_class_stack_plotly_lists_the_classes(
    classification: ExplanationContext, plotly_panel: PlotlyPanel
) -> None:
    ClassStackLayer("uniform").draw(classification, plotly_panel)
    assert [trace.name for trace in plotly_panel.fig().data] == ["low", "mid", "high"]


def test_class_stack_weighted_categories_draw_grouped_violins_edge_case(
    island: IslandFactory, mpl_panel: MatplotlibPanel
) -> None:
    ClassStackLayer("kernel").draw(island(0.1), mpl_panel)
    assert len(mpl_panel.ax().collections) > 0
    assert [label.get_text() for label in mpl_panel.ax().get_xticklabels()] == ["0.0", "1.0", "2.0"]


def test_class_stack_unweighted_categories_use_the_observed_probabilities(
    island: IslandFactory, plotly_panel: PlotlyPanel
) -> None:
    ClassStackLayer("kernel", {"categorical_weighted": False}).draw(island(0.1), plotly_panel)
    first_class = plotly_panel.fig().data[0]
    assert sorted(set(np.round(first_class.y, 6))) == [0.1, 0.4, 0.9]


def test_class_stack_needs_a_classifier(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="at least two classes"):
        ClassStackLayer("uniform").draw(regression, mpl_panel)


# ---------------------------------------------------------------------------
# ClassDensityLayer
# ---------------------------------------------------------------------------


def test_class_density_draws_one_density_per_class(
    classification: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    ClassDensityLayer().draw(classification, mpl_panel)
    areas = [item for item in mpl_panel.ax().collections if isinstance(item, PolyCollection)]
    legend = mpl_panel.ax().get_legend()
    assert len(areas) == len(legend.get_texts())
    assert len(mpl_panel.ax().get_yticks()) == 0


def test_class_density_keeps_the_y_ticks_and_drops_the_legend_on_request(
    classification: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    ClassDensityLayer({"hide_yticks": False, "legend": False}).draw(classification, mpl_panel)
    assert mpl_panel.ax().get_legend() is None
    assert len(mpl_panel.ax().get_yticks()) > 0


def test_class_density_stacks_categories_as_bars_edge_case(
    island: IslandFactory, mpl_panel: MatplotlibPanel
) -> None:
    ClassDensityLayer({"categorical_counts": False}).draw(island(0.1), mpl_panel)
    heights = [patch.get_height() for patch in mpl_panel.ax().patches]
    assert max(heights) <= 1.0 + 1e-9


def test_class_density_needs_a_classifier(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="at least two classes"):
        ClassDensityLayer().draw(regression, mpl_panel)


# ---------------------------------------------------------------------------
# ClassDistributionLayer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["violin", "box"])
def test_class_distribution_draws_each_kind(
    kind: str, island: IslandFactory, mpl_panel: MatplotlibPanel
) -> None:
    ClassDistributionLayer({"kind": kind}).draw(island(0.1), mpl_panel)
    assert len(mpl_panel.ax().collections) + len(mpl_panel.ax().patches) > 0


def test_class_distribution_plotly_groups_the_classes(
    island: IslandFactory, plotly_panel: PlotlyPanel
) -> None:
    ClassDistributionLayer().draw(island(0.1), plotly_panel)
    assert [trace.name for trace in plotly_panel.fig().data] == ["A", "B"]


def test_class_distribution_needs_a_categorical_feature_edge_case(
    classification: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="categorical"):
        ClassDistributionLayer().draw(classification, mpl_panel)


def test_class_distribution_rejects_a_regressor_and_an_unknown_kind(
    regression: ExplanationContext, island: IslandFactory, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="at least two classes"):
        ClassDistributionLayer().draw(regression, mpl_panel)
    with pytest.raises(ValueError, match="kind"):
        ClassDistributionLayer({"kind": "strip"}).draw(island(0.1), mpl_panel)


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer", [ClassStackLayer("kernel"), ClassDensityLayer()])
def test_class_layers_check_a_classifier(
    layer: ClassStackLayer | ClassDensityLayer, classification: ExplanationContext
) -> None:
    layer.check(classification)


def test_class_distribution_layer_checks_a_categorical_classifier(
    island: Callable[[float], ExplanationContext],
) -> None:
    ClassDistributionLayer().check(island(0.1))


@pytest.mark.parametrize(
    "layer", [ClassStackLayer("kernel"), ClassDensityLayer(), ClassDistributionLayer()]
)
def test_class_layers_reject_a_regression(
    layer: ClassStackLayer | ClassDensityLayer | ClassDistributionLayer,
    regression: ExplanationContext,
) -> None:
    with pytest.raises(ValueError, match="model is a regression"):
        layer.check(regression)


def test_class_layers_reject_a_categorical_regression_edge_case(
    categorical_regression: ExplanationContext,
) -> None:
    with pytest.raises(ValueError, match="model is a regression"):
        ClassDistributionLayer().check(categorical_regression)


def test_class_distribution_layer_rejects_a_numerical_feature(
    classification: ExplanationContext,
) -> None:
    with pytest.raises(ValueError, match="'x1' is numerical"):
        ClassDistributionLayer().check(classification)


def test_class_stack_layer_check_rejects_a_missing_locality(
    classification: ExplanationContext,
) -> None:
    with pytest.raises(ValueError, match="'gauss' locality"):
        ClassStackLayer("gauss").check(classification)
