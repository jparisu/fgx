"""Package-private helpers shared by the lining elements.

They turn polylines into drawable segments (non-finite values become gaps),
and group per-segment widths or opacities into a few levels so that a
weighted line renders as at most :data:`MAX_PLOTLY_LEVELS` plotly traces
instead of one trace per segment.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MAX_PLOTLY_LEVELS = 16
"""Maximum number of plotly traces a weighted line element emits (one per level)."""


def polyline_segments(
    polylines: Sequence[tuple[np.ndarray, np.ndarray]],
    values: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten polylines into their drawable two-point segments.

    A segment is drawable when both endpoints are finite and, with ``values``,
    its value is finite too; every other segment is dropped (a gap).

    Args:
        polylines: One ``(x, y)`` pair of equal-length float arrays per line.
        values: Optional per-segment values, one array of ``len(x) - 1`` per line.

    Returns:
        ``(segments, continues, segment_values)``: the ``(S, 2, 2)`` array of
        ``[[x0, y0], [x1, y1]]`` drawable segments; a ``(S,)`` boolean array that
        is ``True`` when a segment starts where the previous one ended (same
        line, no gap); and the ``(S,)`` per-segment values (zeros without
        ``values``).

    Raises:
        ValueError: If ``values`` does not hold ``len(x) - 1`` values per line.
    """
    if values is not None and len(values) != len(polylines):
        raise ValueError("values must have one array per polyline")
    segment_parts: list[np.ndarray] = []
    continue_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    for index, (x, y) in enumerate(polylines):
        if x.size < 2:
            continue
        points = np.column_stack((x, y))
        finite_point = np.isfinite(points).all(axis=1)
        keep = finite_point[:-1] & finite_point[1:]
        segment_value = values[index] if values is not None else np.zeros(x.size - 1)
        if segment_value.size != x.size - 1:
            raise ValueError("each values array must have len(x) - 1 entries")
        keep &= np.isfinite(segment_value)
        if not keep.any():
            continue
        segment_parts.append(np.stack((points[:-1][keep], points[1:][keep]), axis=1))
        previous_kept = np.concatenate(([False], keep[:-1]))
        continue_parts.append(previous_kept[keep])
        value_parts.append(segment_value[keep])
    if not segment_parts:
        return np.empty((0, 2, 2)), np.empty(0, dtype=bool), np.empty(0)
    return (
        np.concatenate(segment_parts),
        np.concatenate(continue_parts),
        np.concatenate(value_parts),
    )


def quantize_levels(
    values: np.ndarray, max_levels: int = MAX_PLOTLY_LEVELS
) -> tuple[np.ndarray, np.ndarray]:
    """Group values into at most ``max_levels`` representative levels.

    With at most ``max_levels`` distinct values every value keeps its exact
    level. Otherwise ``[min, max]`` is split into ``max_levels`` equal-width
    bins and each non-empty bin is represented by the mean of its members.

    Args:
        values: Finite values to group.
        max_levels: Maximum number of levels (at least 1).

    Returns:
        ``(labels, levels)``: the level index of every value and the ascending
        representative value of every level.

    Raises:
        ValueError: If ``max_levels`` is smaller than 1.
    """
    if max_levels < 1:
        raise ValueError("max_levels must be at least 1")
    unique, inverse = np.unique(values, return_inverse=True)
    if unique.size <= max_levels:
        return inverse.reshape(-1), unique
    edges = np.linspace(float(values.min()), float(values.max()), max_levels + 1)
    bins = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, max_levels - 1)
    _, labels = np.unique(bins, return_inverse=True)
    labels = labels.reshape(-1)
    levels = np.bincount(labels, weights=values) / np.bincount(labels)
    return labels, levels


def joined_path(
    segments: np.ndarray, continues: np.ndarray, selected: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return one NaN-separated polyline drawing the selected segments.

    Consecutive selected segments of the same line are joined into one run,
    so the result has one vertex per segment plus one end vertex and one NaN
    separator per run.

    Args:
        segments: ``(S, 2, 2)`` drawable segments.
        continues: ``(S,)`` flags from :func:`polyline_segments`.
        selected: ``(S,)`` boolean selection of segments to draw.

    Returns:
        ``(x, y)`` float arrays with NaN between disconnected runs.

    Raises:
        ValueError: If ``segments``, ``continues`` and ``selected`` disagree in length.
    """
    if not (segments.shape[0] == continues.size == selected.size):
        raise ValueError("segments, continues and selected must have the same length")
    indices = np.flatnonzero(selected)
    if indices.size == 0:
        return np.empty(0), np.empty(0)
    next_selected = np.concatenate((selected[1:], [False]))
    next_continues = np.concatenate((continues[1:], [False]))
    ends_run = ~(next_selected & next_continues)[indices]
    counts = 1 + 2 * ends_run.astype(int)
    offsets = np.cumsum(counts) - counts
    xs = np.empty(int(counts.sum()))
    ys = np.empty_like(xs)
    xs[offsets] = segments[indices, 0, 0]
    ys[offsets] = segments[indices, 0, 1]
    end_offsets = offsets[ends_run]
    xs[end_offsets + 1] = segments[indices[ends_run], 1, 0]
    ys[end_offsets + 1] = segments[indices[ends_run], 1, 1]
    xs[end_offsets + 2] = np.nan
    ys[end_offsets + 2] = np.nan
    return xs[:-1], ys[:-1]


def as_segment_list(segments: np.ndarray) -> Sequence[np.ndarray]:
    """Return ``(S, 2, 2)`` segments as the sequence of ``(2, 2)`` vertex arrays matplotlib expects.

    Args:
        segments: Drawable segments from :func:`polyline_segments`.

    Returns:
        A list with one ``(2, 2)`` array view per segment (no data copy).
    """
    return list(segments)


def segment_values(values: Sequence[float], point_count: int, name: str) -> Sequence[float]:
    """Return one value per segment of a polyline of ``point_count`` points.

    Values given per segment (``point_count - 1``) are returned as they are;
    values given per point (``point_count``) become the mean of the two end
    points of each segment.

    Args:
        values: One value per segment or one per point.
        point_count: Number of polyline points.
        name: Argument name, for the error message.

    Returns:
        The per-segment values.

    Raises:
        ValueError: If ``values`` has neither ``point_count - 1`` nor
            ``point_count`` entries.
    """
    if len(values) == point_count - 1:
        return values
    if len(values) == point_count:
        array = np.asarray(values, dtype=float)
        return list((array[:-1] + array[1:]) / 2.0)
    raise ValueError(f"{name} must have length len(x) - 1 (per segment) or len(x) (per point)")
