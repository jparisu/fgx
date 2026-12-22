"""Many-curve element with count-adaptive opacity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.lining.LineBundle import LineBundle
from fgx.visualizing.elementing.lining.LineParameter import LineParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel, PlotlyPanel

_DEFAULT_COLOR = Color((0.0, 0.0, 0.0, 1.0))


class LineCloud(DataPlotter):
    """Overlay many same-colored curves with automatic, count-aware opacity.

    All curves share one x grid and one color and are drawn as a single
    efficient :class:`LineBundle`. Curves may be masked, so each is clipped to
    the region where its ``mask`` is true (contiguous runs become separate
    segments); this reproduces per-bin or local ICE segments. A non-finite
    value (e.g. NaN) also splits its curve (a gap).

    With ``widths`` every curve point carries a line width (e.g. width-weighted
    l-ICE curves, whose width follows the locality weight); each segment is
    drawn with the mean width of its two end points. The whole cloud is still
    one :class:`LineBundle`: one ``LineCollection`` on matplotlib and at most 16
    traces on plotly, whatever the number of curves.

    A run of a single point has no line and is not drawn, unless
    ``point_spans`` gives each x value an interval: the point is then drawn as
    a flat segment across the interval of its x value (e.g. an m-ICE curve
    whose bin holds one grid value).

    Opacity resolution:

    - **Explicit** -- when ``alpha`` is given, every line uses it directly.
    - **Adaptive** -- otherwise the opacity is derived from how many lines
      effectively overlap, so a sparse overlay (few lines per x) is drawn more
      opaque and stays visible, while a dense overlay converges to ``min_alpha``.
      The value is ``clip(alpha_factor / overlap, min_alpha, max_alpha)`` where
      ``overlap`` is the mean number of lines covering a populated x position.
      This keeps techniques that draw fewer overlapping lines (e.g. m-ICE, whose
      lines only span their own bin) as visible as a full ICE overlay.
    """

    _param_class = LineParameter

    def __init__(
        self,
        series: Sequence[Sequence[float]],
        x: Sequence[float] | None = None,
        mask: Sequence[Sequence[bool]] | None = None,
        color: Color | None = None,
        alpha: float | None = None,
        min_alpha: float = 0.15,
        max_alpha: float = 1.0,
        alpha_factor: float = 12.0,
        linewidth: float | None = 0.8,
        max_lines: int | None = None,
        params: LineParameter | None = None,
        widths: Sequence[Sequence[float]] | np.ndarray | None = None,
        point_spans: Sequence[Sequence[float]] | np.ndarray | None = None,
    ) -> None:
        """Store the curves, mask, color, and opacity policy.

        Args:
            series: One inner sequence per curve; all share the same length.
            x: Shared x values; defaults to ``0..len-1`` when omitted.
            mask: Optional per-point boolean mask (same shape as ``series``);
                a curve is only drawn where its mask is true. Defaults to all.
            color: Shared line color; defaults to opaque black.
            alpha: Explicit opacity for every line. When ``None`` the opacity is
                computed adaptively from the effective line overlap.
            min_alpha: Floor for the adaptive opacity (the dense-overlay value).
            max_alpha: Ceiling for the adaptive opacity (the sparse-overlay value).
            alpha_factor: Numerator of the inverse-overlap law; larger values
                make the overlay less transparent overall.
            linewidth: Shared line width in points.
            max_lines: Optional cap; when the curve count exceeds it, an evenly
                spaced subset is drawn (and the overlap is measured on it).
            params: Optional base styling (currently unused beyond the explicit
                arguments; kept for :class:`DataPlotter` symmetry).
            widths: Optional per-point line widths in points, same shape as
                ``series``. When given they replace ``linewidth``; a non-finite
                width hides the segments touching that point.
            point_spans: Optional ``(start, end)`` interval of each x value. A
                run of a single point is drawn flat across the interval of its
                x value; without it, such a run is not drawn.

        Raises:
            ValueError: If ``series`` is empty or not 2-D, if ``x`` / ``mask``
                / ``widths`` shapes are inconsistent with ``series``, or if
                ``point_spans`` is not one finite ``(start, end)`` pair with
                ``start <= end`` per x value.
        """
        super().__init__(params)
        matrix = _as_matrix(series, dtype=float, name="series")
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError("series must be a non-empty 2-D collection of curves")
        length = matrix.shape[1]
        if x is None:
            xs = np.arange(length, dtype=float)
        else:
            xs = np.asarray(x, dtype=float).reshape(-1)
            if xs.size != length:
                raise ValueError("x length must match the curve length")
        if mask is None:
            mask_matrix = np.ones_like(matrix, dtype=bool)
        else:
            mask_matrix = _as_matrix(mask, dtype=bool, name="mask")
            if mask_matrix.shape != matrix.shape:
                raise ValueError("mask shape must match series shape")
        width_matrix: np.ndarray | None = None
        if widths is not None:
            width_matrix = _as_matrix(widths, dtype=float, name="widths")
            if width_matrix.shape != matrix.shape:
                raise ValueError("widths shape must match series shape")
        self._x = xs
        self._point_spans = None if point_spans is None else _as_spans(point_spans, length)
        self._series = matrix
        self._mask = mask_matrix
        self._widths = width_matrix
        self._color = color if color is not None else _DEFAULT_COLOR
        self._alpha = alpha
        self._min_alpha = float(min_alpha)
        self._max_alpha = float(max_alpha)
        self._alpha_factor = float(alpha_factor)
        self._linewidth = linewidth
        self._max_lines = max_lines

    def _selected_rows(self) -> np.ndarray:
        count = self._series.shape[0]
        if self._max_lines is None or count <= self._max_lines:
            return np.arange(count)
        return np.unique(np.linspace(0, count - 1, self._max_lines).astype(int))

    def _drawable(self) -> np.ndarray:
        """Return the per-point mask of points that can be drawn (masked in and finite)."""
        drawable: np.ndarray = (
            self._mask & np.isfinite(self._series) & np.isfinite(self._x)[None, :]
        )
        if self._widths is not None:
            drawable &= np.isfinite(self._widths)
        return drawable

    def effective_overlap(self) -> float:
        """Return the mean number of drawn lines covering a populated x position."""
        mask = self._drawable()[self._selected_rows()]
        column_counts = mask.sum(axis=0)
        populated = column_counts[column_counts > 0]
        return float(populated.mean()) if populated.size else 0.0

    def effective_alpha(self) -> float:
        """Return the opacity applied to every line (explicit or adaptive)."""
        if self._alpha is not None:
            return float(self._alpha)
        overlap = self.effective_overlap()
        if overlap <= 0.0:
            return self._min_alpha
        raw = self._alpha_factor / overlap
        return float(min(self._max_alpha, max(self._min_alpha, raw)))

    def _runs(self) -> list[tuple[int, np.ndarray]]:
        """Return ``(row, indices)`` for every drawable run.

        A run needs two points, or one when ``point_spans`` is given.
        """
        shortest = 2 if self._point_spans is None else 1
        drawable = self._drawable()
        runs: list[tuple[int, np.ndarray]] = []
        for row in self._selected_rows():
            active = np.flatnonzero(drawable[row])
            if active.size < shortest:
                continue
            for run in np.split(active, np.flatnonzero(np.diff(active) != 1) + 1):
                if run.size >= shortest:
                    runs.append((int(row), run))
        return runs

    def _polyline(self, row: int, run: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the x and y values of a run; a single point spans its interval."""
        spans = self._point_spans
        if run.size == 1 and spans is not None:
            return spans[run[0]], np.repeat(self._series[row, run[0]], 2)
        return self._x[run], self._series[row][run]

    def _polylines(self) -> list[tuple[list[float], list[float]]]:
        return [
            (xs.tolist(), ys.tolist())
            for xs, ys in (self._polyline(row, run) for row, run in self._runs())
        ]

    def _bundle(self) -> LineBundle:
        params = LineParameter(
            color=self._color,
            linewidth=self._linewidth,
            alpha=self.effective_alpha(),
        )
        runs = self._runs()
        polylines = [self._polyline(row, run) for row, run in runs]
        if self._widths is None:
            return LineBundle(polylines, params)
        segment_widths = [_segment_widths(self._widths[row][run]) for row, run in runs]
        return LineBundle(polylines, params, widths=segment_widths)

    def render_matplotlib(
        self,
        panel: MatplotlibPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the cloud as one :class:`LineBundle` (one ``LineCollection``).

        Args:
            panel: Target matplotlib panel.
            params: Optional call-site styling overriding the bundle styling.
        """
        self._bundle().render_matplotlib(panel, params)

    def render_plotly(
        self,
        panel: PlotlyPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the cloud as one :class:`LineBundle` (one trace, or one per width level).

        Args:
            panel: Target plotly panel.
            params: Optional call-site styling overriding the bundle styling.

        Raises:
            ImportError: If plotly is not installed.
        """
        self._bundle().render_plotly(panel, params)


def _segment_widths(point_widths: np.ndarray) -> np.ndarray:
    """Return the width of each segment of a run: the mean of its two end points.

    A single point (drawn across its span) keeps its own width.
    """
    if point_widths.size == 1:
        return point_widths
    return np.asarray((point_widths[:-1] + point_widths[1:]) / 2.0)


def _as_spans(point_spans: Any, length: int) -> np.ndarray:
    """Return ``point_spans`` as a ``(length, 2)`` array of finite, ordered intervals.

    Raises:
        ValueError: If the spans are not one finite ``(start, end)`` pair with
            ``start <= end`` per x value.
    """
    spans = _as_matrix(point_spans, dtype=float, name="point_spans")
    if spans.shape != (length, 2):
        raise ValueError("point_spans must hold one (start, end) pair per x value")
    if not np.all(np.isfinite(spans)) or np.any(spans[:, 0] > spans[:, 1]):
        raise ValueError("point_spans must hold finite intervals with start <= end")
    return spans


def _as_matrix(values: Any, dtype: type, name: str) -> np.ndarray:
    """Return ``values`` as a 2-D array of ``dtype``.

    Raises:
        ValueError: If ``values`` is ragged (rows of different lengths).
    """
    try:
        return np.asarray(values, dtype=dtype)
    except ValueError as error:
        raise ValueError(f"{name} must be a rectangular 2-D collection") from error
