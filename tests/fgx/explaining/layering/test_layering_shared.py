"""Unit tests for the package-private helpers of fgx.explaining.layering."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.explaining.layering import _shared
from fgx.explaining.summarizing import ExplanationSummary1D, FeatureKind
from fgx.mathing.localiting.kerneling import DegeneratedKernel
from fgx.visualizing import Color, MatplotlibPanel

IslandFactory = Callable[[float], ExplanationContext]


def test_palette_follows_the_standard_localities() -> None:
    assert _shared.palette("uniform") == ("lightblue", "navy")
    assert _shared.palette("kernel") == ("mediumseagreen", "darkgreen")
    assert _shared.palette("my-locality") == ("lightgrey", "dimgrey")
    assert _shared.palette(None) == ("lightgrey", "dimgrey")


def test_explanation_summary_carries_the_feature_kind(
    categorical_regression: ExplanationContext,
) -> None:
    summary = _shared.explanation_summary(categorical_regression, "uniform")
    assert summary.feature_kind() is FeatureKind.CATEGORICAL
    np.testing.assert_array_equal(_shared.feature_positions(summary), [0.0, 1.0, 2.0])


def test_raw_data_of_a_regressor(regression: ExplanationContext) -> None:
    raw = _shared.raw_data(regression)
    assert raw.x.shape == raw.y.shape == (40,)
    assert raw.classes is None and raw.probabilities is None


def test_raw_data_of_a_classifier_selects_a_class(classification: ExplanationContext) -> None:
    raw = _shared.raw_data(classification, "high")
    assert raw.probabilities is not None
    np.testing.assert_array_equal(raw.y, raw.probabilities["high"])
    assert set(raw.classes.tolist()) == {"low", "mid", "high"}  # type: ignore[union-attr]


def test_raw_data_of_categories_uses_their_positions_edge_case(
    categorical_regression: ExplanationContext,
) -> None:
    np.testing.assert_array_equal(_shared.raw_data(categorical_regression).x, [2, 0, 1, 0, 2, 0])


def test_kernel_locality_finds_a_locality_by_name(island: IslandFactory) -> None:
    assert isinstance(_shared.kernel_locality(island(0.1), "kernel"), DegeneratedKernel)
    assert _shared.kernel_locality(island(0.1), "missing") is None


def test_feature_positions_reject_a_non_numeric_numerical_summary(
    categorical_regression: ExplanationContext,
) -> None:
    explanation = categorical_regression.generate("uniform")
    summary = ExplanationSummary1D(explanation, None, FeatureKind.NUMERICAL)
    with pytest.raises(ValueError):
        _shared.feature_positions(summary)


def test_grouped_class_probabilities_follows_the_given_categories() -> None:
    feature = np.array(["b", "a", "b", "zz"])
    probabilities = {"A": np.array([0.1, 0.2, 0.3, 0.4]), "B": np.array([0.9, 0.8, 0.7, 0.6])}
    labels, data = _shared.grouped_class_probabilities(
        feature, probabilities, ["A", "B"], ["b", "a"]
    )
    assert labels == ["b", "a"]
    assert data == [[[0.1, 0.3], [0.9, 0.7]], [[0.2], [0.8]]]  # "zz" is not a category
    with pytest.raises(KeyError):
        _shared.grouped_class_probabilities(feature, probabilities, ["C"], ["a"])


def test_single_point_segments() -> None:
    xs, ys = _shared.single_point_segments(
        [([0.0, 1.0], [1.0, 1.0]), ([2.0], [5.0]), ([3.0], [np.nan])]
    )
    np.testing.assert_array_equal(xs, [2.0, 3.0])
    assert ys[0] == 5.0 and np.isnan(ys[1])
    assert _shared.single_point_segments([])[0].size == 0


def test_bin_segments_cut_a_marginal_mean_per_bin(regression: ExplanationContext) -> None:
    segments = _shared.bin_segments(_shared.explanation_summary(regression, "marginal"))
    assert len(segments) > 1
    assert sum(len(xs) for xs, _ in segments) == 12


def test_marginal_spans_give_each_value_its_bin(month: ExplanationContext) -> None:
    x = np.arange(1.0, 13.0)
    spans = _shared.marginal_spans(month, "marginal", x)
    assert spans is not None
    np.testing.assert_allclose(spans, np.column_stack([x - 0.5, x + 0.5]))


def test_marginal_spans_follow_silverman_bins(regression: ExplanationContext) -> None:
    x = _shared.feature_positions(_shared.explanation_summary(regression, "marginal"))
    spans = _shared.marginal_spans(regression, "marginal", x)
    assert spans is not None
    assert np.all((spans[:, 0] <= x) & (x <= spans[:, 1]))


def test_marginal_spans_are_none_without_a_marginal_locality_edge_case(
    month: ExplanationContext,
) -> None:
    x = np.arange(1.0, 13.0)
    assert _shared.marginal_spans(month, "uniform", x) is None
    assert _shared.marginal_spans(month, "kernel", x) is None
    assert _shared.marginal_spans(month, "missing", x) is None


def test_bin_segments_draw_a_one_point_bin_flat_across_its_span(
    month: ExplanationContext,
) -> None:
    summary = _shared.explanation_summary(month, "marginal")
    spans = _shared.marginal_spans(month, "marginal", _shared.feature_positions(summary))
    segments = _shared.bin_segments(summary, spans)
    assert len(segments) == 12
    first_x, first_y = segments[0]
    assert first_x == [0.5, 1.5] and first_y[0] == first_y[1]
    assert all(len(xs) == 1 for xs, _ in _shared.bin_segments(summary))


def test_draw_markers_draws_finite_points_only(mpl_panel: MatplotlibPanel) -> None:
    navy = Color.from_name("navy")
    _shared.draw_markers(
        np.array([0.0, 1.0, 2.0]), np.array([1.0, np.nan, 3.0]), navy, 20.0, mpl_panel
    )
    offsets = mpl_panel.ax().collections[0].get_offsets()
    np.testing.assert_array_equal(np.asarray(offsets), [[0.0, 1.0], [2.0, 3.0]])
    _shared.draw_markers(np.array([0.0]), np.array([np.nan]), navy, 20.0, mpl_panel)
    assert len(mpl_panel.ax().collections) == 1  # nothing drawn without finite points


def test_selected_rows_spread_evenly() -> None:
    np.testing.assert_array_equal(_shared.selected_rows(5, None), np.arange(5))
    np.testing.assert_array_equal(_shared.selected_rows(10, 3), [0, 4, 9])
    np.testing.assert_array_equal(_shared.selected_rows(2, 5), [0, 1])


def test_ordered_classes_prefer_the_model_order() -> None:
    assert _shared.ordered_classes(["b", "a", "b"], ["a", "b", "c"]) == ["a", "b", "c"]
    assert _shared.ordered_classes(["b", "a", "b"], []) == ["b", "a"]


def test_class_colors_take_one_palette_color_per_class() -> None:
    colors = _shared.class_colors("tab10", 3)
    assert len(colors) == 3
    assert len({color.to_rgba() for color in colors}) == 3
    assert len(_shared.class_colors("tab10", 1)) == 1


def test_raw_data_rejects_an_unknown_class(classification: ExplanationContext) -> None:
    with pytest.raises(ValueError):
        _shared.raw_data(classification, "none")


def test_explanation_summary_of_a_missing_locality_raises(regression: ExplanationContext) -> None:
    with pytest.raises(KeyError):
        _shared.explanation_summary(regression, "missing")


def test_raw_data_reads_string_columns(island: IslandFactory) -> None:
    raw = _shared.raw_data(island(0.0))
    assert isinstance(raw.feature, np.ndarray)
    assert pd.Series(raw.feature).nunique() == 3
