"""Render the study-feature marginal distribution into a distribution cell."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.explaining._shared import (
    bar_edges,
    category_positions,
    finite_max,
    observed_categories,
    validate_choice,
)
from fgx.explaining.summarizing import FeatureKind
from fgx.explaining.techniquing._shared import merge_params, render_plotter
from fgx.mathing.distributing.sampling import KDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, DegeneratedKernel, GaussianKernel
from fgx.visualizing import (
    Color,
    DistributionPlot,
    FilledLinePlot,
    HistogramParameter,
    LineParameter,
    LinePlot,
    RugPlot,
    ScatterParameter,
)
from fgx.visualizing.elementing.canvasing import Canvas, MatplotlibCanvas, PlotlyCanvas

_RELIABILITY_UNITS = ("relative", "count")


class FeatureDistributionBox:
    """Draw a histogram (+ rug, + optional PDF, + optional K line) of one study feature.

    Reuses ``visualizing.plotting`` (``DistributionPlot`` + ``RugPlot`` + a KDE
    ``LinePlot``). Numerical features use raw values; categorical features are
    drawn as one bar per category at positions ``0 .. gamma - 1``.

    The optional normalization-factor line (``reliability``) is drawn in the
    units of the bars. With ``reliability_units="count"`` the values are the
    absolute ``K_{x_S} = sum_i K(x_S, x_S^(i)) ~= N p(x_S)`` (paper Eq. (7)):
    over a count histogram the line is ``K_{x_S}`` times the bin width (the
    expected count of a bin), over a density histogram ``K_{x_S} / N`` (a
    density, equal to the KDE of the feature with the same kernel). With
    ``"relative"`` units the values lie in ``[0, 1]`` and the line's peak is
    drawn at the height of the tallest bar.
    """

    def default_params(self) -> dict[str, Any]:
        """Return the default distribution-box style.

        Returns:
            The style keys and their default values.
        """
        return {
            "color": "lightgrey",
            "edge_color": "grey",
            "rug": True,
            "rug_color": "dimgrey",
            "rug_size": 20.0,  # marker area (points^2) of each per-instance rug tick
            "bins": "auto",
            # Categorical study feature: relative bar width in [0, 1]; < 1 leaves
            # a horizontal gap between adjacent category bars. Heights are the raw
            # per-category counts.
            "bar_width": 0.8,
            # Categorical study feature: the ordered categories, drawn at
            # positions 0 .. gamma - 1 (values that are not a category are not
            # counted). None -> the observed values, sorted when comparable.
            "categories": None,
            "pdf": False,
            "pdf_color": "darkgreen",  # tie the density curve to the l-PDP palette
            "pdf_fill": True,  # shade the area under the KDE line
            "pdf_fill_alpha": 0.3,
            # (lo, hi) range the KDE line spans; None -> the data min/max. Set it
            # to the studied-feature grid range so the line reaches the plot edges
            # instead of stopping where the samples end.
            "pdf_range": None,
            # One-dimensional kernel of the KDE line (a DegeneratedKernel, e.g. the
            # marginal of the l-PDP "kernel" locality, so a cyclic feature gets a
            # cyclic density). None -> GaussianKernel with Bandwidth.from_silverman.
            "pdf_kernel": None,
            "reliability": None,  # optional (x, values) tuple for a l-PDP K line
            # "relative": values in [0, 1], peak drawn at the tallest bar.
            # "count": absolute K ~= N p(x), drawn in the units of the bars.
            "reliability_units": "relative",
            "reliability_color": "darkgreen",
            "reliability_fill": True,  # shade the area under the normalization (K) line
            "reliability_fill_alpha": 0.3,
            # Headroom above the tallest bar: the tallest bar occupies
            # (1 - top_space_factor) of the vertical space (0.05 -> 95%).
            "top_space_factor": 0.05,
        }

    def render(
        self,
        values: Sequence[Any],
        canvas: Canvas,
        backend: str,
        feature_kind: FeatureKind = FeatureKind.NUMERICAL,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Render the distribution of ``values`` into ``canvas``.

        Args:
            values: The study-feature value of every instance.
            canvas: Target cell canvas.
            backend: ``"matplotlib"`` or ``"plotly"``.
            feature_kind: Numerical (histogram, rug, optional KDE and K line)
                or categorical (one bar per category).
            params: Optional overrides of :meth:`default_params`.

        Raises:
            ValueError: If ``reliability_units`` is not ``"relative"`` or
                ``"count"``, or the backend is not supported.
        """
        style = merge_params(self.default_params(), params)
        units = validate_choice("reliability_units", style["reliability_units"], _RELIABILITY_UNITS)
        numeric, bins = self._as_numeric(
            values, feature_kind, style["bins"], float(style["bar_width"]), style["categories"]
        )
        pdf = bool(style["pdf"]) and feature_kind is FeatureKind.NUMERICAL
        raw_counts, bin_edges = np.histogram(numeric, bins=bins)
        total = float(raw_counts.sum())
        if pdf and total > 0.0:
            heights = raw_counts / (total * np.diff(bin_edges))  # matches density=True bars
        else:
            heights = raw_counts.astype(float)
        data_max = finite_max(heights)
        histogram = DistributionPlot(
            list(numeric),
            kind="histogram",
            bins=bins,
            params=HistogramParameter(
                color=Color.from_name(style["color"]),
                edge_color=Color.from_name(style["edge_color"]),
                density=pdf or None,
            ),
        )
        render_plotter(histogram, canvas, backend)
        if pdf:
            data_max = max(data_max, self._render_pdf(numeric, style, canvas, backend))
        if style["rug"] and feature_kind is FeatureKind.NUMERICAL:
            self._render_rug(numeric, style, canvas, backend)
        if style["reliability"] is not None:
            rel_x, rel_y = self._reliability_line(
                style["reliability"], units, heights, bin_edges, total if pdf else None
            )
            data_max = max(data_max, finite_max(rel_y))
            self._render_reliability(rel_x, rel_y, style, canvas, backend)
        self._apply_top_space(canvas, backend, float(style["top_space_factor"]), data_max)

    @staticmethod
    def _render_pdf(
        numeric: np.ndarray, style: dict[str, Any], canvas: Canvas, backend: str
    ) -> float:
        """Draw the KDE density line and return its peak."""
        pdf_range = style["pdf_range"]
        lo = float(pdf_range[0]) if pdf_range is not None else float(np.min(numeric))
        hi = float(pdf_range[1]) if pdf_range is not None else float(np.max(numeric))
        grid, density = _kde_curve(numeric, lo, hi, kernel=style["pdf_kernel"])
        pdf_color = Color.from_name(style["pdf_color"])
        if style["pdf_fill"]:
            pdf_plot: FilledLinePlot | LinePlot = FilledLinePlot(
                grid,
                density,
                fill_alpha=float(style["pdf_fill_alpha"]),
                params=LineParameter(color=pdf_color),
            )
        else:
            pdf_plot = LinePlot(grid, density, LineParameter(color=pdf_color))
        render_plotter(pdf_plot, canvas, backend)
        return finite_max(density)

    @staticmethod
    def _render_rug(
        numeric: np.ndarray, style: dict[str, Any], canvas: Canvas, backend: str
    ) -> None:
        """Draw one ``|`` tick per instance at the bottom of the cell."""
        rug = RugPlot(
            list(numeric),
            y=0.0,
            params=ScatterParameter(
                color=Color.from_name(style["rug_color"]),
                size=float(style["rug_size"]),
                marker="|",
            ),
        )
        render_plotter(rug, canvas, backend)

    @staticmethod
    def _reliability_line(
        reliability: tuple[Any, Any],
        units: str,
        heights: np.ndarray,
        bin_edges: np.ndarray,
        density_total: float | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the K line ``(x, y)`` in the units of the drawn bars.

        ``relative`` values (in ``[0, 1]``) are scaled so 1 reaches the tallest
        bar. ``count`` values (``K ~= N p(x)``) become ``K / N`` over a density
        histogram (``density_total`` is ``N``, the number of instances) and,
        over a count histogram, ``K`` times the width of the bin under ``x``:
        the expected count of that bin.
        """
        rel_x = np.asarray(reliability[0], dtype=float).reshape(-1)
        rel_y = np.asarray(reliability[1], dtype=float).reshape(-1)
        if units == "relative":
            return rel_x, rel_y * finite_max(heights)
        if density_total is not None:
            return rel_x, rel_y / density_total if density_total > 0.0 else rel_y
        widths = np.diff(bin_edges)
        if widths.size == 0:
            return rel_x, rel_y
        bins = np.clip(np.searchsorted(bin_edges, rel_x, side="right") - 1, 0, widths.size - 1)
        return rel_x, rel_y * widths[bins]

    @staticmethod
    def _render_reliability(
        rel_x: np.ndarray, rel_y: np.ndarray, style: dict[str, Any], canvas: Canvas, backend: str
    ) -> None:
        """Draw the normalization-factor (K) line, shaded underneath by default."""
        rel_color = Color.from_name(style["reliability_color"])
        if style["reliability_fill"]:
            rel_plot: FilledLinePlot | LinePlot = FilledLinePlot(
                list(rel_x),
                list(rel_y),
                fill_alpha=float(style["reliability_fill_alpha"]),
                params=LineParameter(color=rel_color, linewidth=2.0),
            )
        else:
            rel_plot = LinePlot(
                list(rel_x), list(rel_y), LineParameter(color=rel_color, linewidth=2.0)
            )
        render_plotter(rel_plot, canvas, backend)

    @staticmethod
    def _apply_top_space(canvas: Canvas, backend: str, top_factor: float, data_max: float) -> None:
        """Add headroom so the tallest bar occupies ``1 - top_factor`` of the height.

        The baseline is pinned at ``0`` and the upper limit set to
        ``data_max / (1 - top_factor)``. On matplotlib the true drawn maximum is
        read from the axis data limits (so it also covers categorical bars); on
        plotly the ``data_max`` computed from the histogram/curves is used.
        """
        if not 0.0 < top_factor < 1.0:
            return
        if isinstance(canvas, MatplotlibCanvas):
            axes = canvas.ax()
            ymax = float(axes.dataLim.ymax)
            if np.isfinite(ymax) and ymax > 0.0:
                axes.set_ylim(0.0, ymax / (1.0 - top_factor))
        elif isinstance(canvas, PlotlyCanvas) and np.isfinite(data_max) and data_max > 0.0:
            canvas.fig().update_yaxes(range=[0.0, data_max / (1.0 - top_factor)])

    @staticmethod
    def _as_numeric(
        values: Sequence[Any],
        feature_kind: FeatureKind,
        bins: int | Sequence[float] | str,
        bar_width: float = 0.8,
        categories: Sequence[Any] | None = None,
    ) -> tuple[np.ndarray, int | Sequence[float] | str]:
        """Return the values to histogram and the bins to use.

        Numerical values are returned as floats with ``bins`` unchanged. A
        categorical value becomes the position of its category (``categories``
        when given, else the observed values sorted when comparable); values
        that are not a category are dropped. The bins then center one bar of
        ``bar_width`` on every position, separated by empty gap bins.
        """
        if feature_kind is FeatureKind.NUMERICAL:
            return np.asarray(values, dtype=float), bins
        order = list(categories) if categories is not None else observed_categories(values)
        positions = category_positions(values, order)
        return positions[np.isfinite(positions)], bar_edges(len(order), bar_width)


def _kde_curve(
    data: np.ndarray,
    lo: float | None = None,
    hi: float | None = None,
    n_points: int = 200,
    kernel: DegeneratedKernel | None = None,
) -> tuple[list[float], list[float]]:
    """Return a KDE density curve for ``data`` computed with the library.

    The density is :meth:`KDEDistribution.pdfs` of ``data`` with ``kernel``, a
    one-dimensional :class:`DegeneratedKernel`. Without a kernel it uses a
    :class:`GaussianKernel` with :meth:`Bandwidth.from_silverman` (unit
    bandwidth when the data has fewer than two values).

    The curve is evaluated over ``[lo, hi]`` (defaulting to the data min/max), so
    passing a wider range extends the (tapering) KDE tails to the plot edges
    instead of stopping where the samples end.
    """
    samples = np.asarray(data, dtype=float).reshape(-1)
    if kernel is None:
        kernel = GaussianKernel(_default_bandwidth(samples))
    lower = float(samples.min()) if lo is None else lo
    upper = float(samples.max()) if hi is None else hi
    grid = np.linspace(lower, upper, n_points)
    density = KDEDistribution(samples.reshape(-1, 1), kernel).pdfs(grid)
    return list(grid), list(density)


def _default_bandwidth(samples: np.ndarray) -> Bandwidth:
    """Return the Silverman bandwidth of ``samples``, or a unit one if degenerate.

    :meth:`Bandwidth.from_silverman` already gives a constant sample the unit
    width; the fallback only covers fewer than two samples.
    """
    try:
        return Bandwidth.from_silverman(samples.reshape(-1, 1))
    except ValueError:
        return Bandwidth.from_value(1.0)
