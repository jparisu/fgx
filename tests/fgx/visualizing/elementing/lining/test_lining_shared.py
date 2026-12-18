"""Unit tests for the package-private lining helpers (segments, levels, joined paths)."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing.elementing.lining._shared import (
    MAX_PLOTLY_LEVELS,
    joined_path,
    polyline_segments,
    quantize_levels,
)

NAN = float("nan")


def _line(x: list[float], y: list[float]) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


# ---------------------------------------------------------------------------
# polyline_segments
# ---------------------------------------------------------------------------


def test_polyline_segments_one_segment_per_vertex_pair() -> None:
    segments, continues, values = polyline_segments([_line([0, 1, 2], [0, 1, 0])])
    np.testing.assert_array_equal(segments[1], [[1.0, 1.0], [2.0, 0.0]])
    assert continues.tolist() == [False, True]
    assert values.tolist() == [0.0, 0.0]


def test_polyline_segments_new_line_does_not_continue() -> None:
    lines = [_line([0, 1, 2], [0, 1, 0]), _line([5, 6], [1, 1])]
    segments, continues, values = polyline_segments(lines, [np.array([1.0, 2.0]), np.array([3.0])])
    assert segments.shape == (3, 2, 2)
    assert continues.tolist() == [False, True, False]
    assert values.tolist() == [1.0, 2.0, 3.0]


def test_polyline_segments_drops_non_finite_vertices_and_values() -> None:
    lines = [_line([0, 1, 2, 3, 4], [0, NAN, 2, 3, 4])]
    segments, continues, values = polyline_segments(lines, [np.array([1.0, 1.0, 1.0, NAN])])
    # Segments 0-1 and 1-2 touch the NaN vertex, 3-4 has a NaN value: only 2-3 is left.
    np.testing.assert_array_equal(segments, [[[2.0, 2.0], [3.0, 3.0]]])
    assert continues.tolist() == [False]
    assert values.tolist() == [1.0]


def test_polyline_segments_short_or_empty_lines_give_nothing() -> None:
    segments, continues, values = polyline_segments([_line([1.0], [1.0]), _line([], [])])
    assert segments.shape == (0, 2, 2) and continues.size == 0 and values.size == 0


def test_polyline_segments_values_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        polyline_segments([_line([0, 1, 2], [0, 1, 0])], [np.array([1.0, 2.0, 3.0])])


# ---------------------------------------------------------------------------
# quantize_levels
# ---------------------------------------------------------------------------


def test_quantize_levels_keeps_few_distinct_values_exact() -> None:
    labels, levels = quantize_levels(np.array([2.0, 1.0, 2.0, 3.0]))
    assert levels.tolist() == [1.0, 2.0, 3.0]
    assert levels[labels].tolist() == [2.0, 1.0, 2.0, 3.0]


def test_quantize_levels_caps_many_values_at_max_levels() -> None:
    values = np.linspace(0.2, 2.7, 1000)
    labels, levels = quantize_levels(values)
    assert levels.size == MAX_PLOTLY_LEVELS
    assert np.all(np.diff(levels) > 0)
    # Every value is represented by the mean of its equal-width bin.
    assert np.max(np.abs(levels[labels] - values)) <= (2.7 - 0.2) / MAX_PLOTLY_LEVELS


def test_quantize_levels_skips_empty_bins() -> None:
    values = np.concatenate((np.zeros(10), np.full(10, 100.0), np.linspace(0, 1, 30)))
    labels, levels = quantize_levels(values, max_levels=4)
    assert levels.size <= 4
    assert set(labels.tolist()) == set(range(levels.size))


def test_quantize_levels_constant_values_give_one_level() -> None:
    labels, levels = quantize_levels(np.full(50, 1.5), max_levels=1)
    assert levels.tolist() == [1.5] and set(labels.tolist()) == {0}


def test_quantize_levels_invalid_max_levels_raises() -> None:
    with pytest.raises(ValueError):
        quantize_levels(np.array([1.0, 2.0]), max_levels=0)


# ---------------------------------------------------------------------------
# joined_path
# ---------------------------------------------------------------------------


def test_joined_path_joins_consecutive_selected_segments() -> None:
    segments, continues, _ = polyline_segments([_line([0, 1, 2, 3], [0, 1, 0, 1])])
    xs, ys = joined_path(segments, continues, np.array([True, True, False]))
    assert xs.tolist() == [0.0, 1.0, 2.0] and ys.tolist() == [0.0, 1.0, 0.0]


def test_joined_path_separates_runs_with_nan() -> None:
    lines = [_line([0, 1, 2, 3], [0, 1, 0, 1]), _line([10, 11], [5, 5])]
    segments, continues, _ = polyline_segments(lines)
    xs, _ = joined_path(segments, continues, np.array([True, False, True, True]))
    np.testing.assert_array_equal(xs, [0.0, 1.0, NAN, 2.0, 3.0, NAN, 10.0, 11.0])


def test_joined_path_does_not_bridge_a_dropped_segment() -> None:
    segments, continues, _ = polyline_segments([_line([0, 1, 2, 3, 4], [0, 1, NAN, 3, 4])])
    xs, _ = joined_path(segments, continues, np.ones(segments.shape[0], dtype=bool))
    np.testing.assert_array_equal(xs, [0.0, 1.0, NAN, 3.0, 4.0])


def test_joined_path_empty_selection() -> None:
    segments, continues, _ = polyline_segments([_line([0, 1], [0, 1])])
    xs, ys = joined_path(segments, continues, np.array([False]))
    assert xs.size == 0 and ys.size == 0


def test_joined_path_selection_shape_mismatch_raises() -> None:
    segments, continues, _ = polyline_segments([_line([0, 1, 2], [0, 1, 0])])
    with pytest.raises(ValueError):
        joined_path(segments, continues, np.array([True, True, True]))
