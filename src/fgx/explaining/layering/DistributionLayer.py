"""Distribution layer: the distribution of the study feature in the reference dataset."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.explaining._shared import (
    bar_edges,
    base_dataframe,
    categories,
    category_positions,
    feature_column,
    feature_configuration,
    feature_kind,
    finite_max,
    study_feature,
    validate_choice,
)
from fgx.explaining.layering._shared import explanation_summary, kernel_locality
from fgx.explaining.layering.Layer import Layer
from fgx.explaining.summarizing import FeatureKind
from fgx.mathing.distributing.sampling import KDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, DegeneratedKernel, GaussianKernel
from fgx.mathing.localiting.marginalizing import BinLimits
from fgx.visualizing import (
    AreaParameter,
    AreaUnderCurve,
    Color,
    Histogram,
    HistogramParameter,
    Line,
    LineParameter,
    Rug,
    ScatterParameter,
)
from fgx.visualizing.elementing.paneling import Panel

RELIABILITY_UNITS = ("auto", "count", "relative")
"""Units of the normalization-factor (K) line."""


class DistributionLayer(Layer):
    """Draw the distribution of the study feature: a histogram, a rug and optional lines.

    A numerical feature gets a histogram (by default the bins of the marginal
    locality: one per integer of an integer feature, Silverman bins otherwise)
    and a rug of one tick per instance; a categorical one gets one bar per
    category at positions ``0 .. gamma - 1``.

    ``pdf`` overlays a density line at the feature values. It uses the layer's
    locality when that is a kernel (the l-PDP kernel by default, a cyclic one
    included), and a Gaussian KDE with the Silverman bandwidth otherwise; the
    bars become densities.

    ``reliability`` overlays the normalization factor
    ``K_{x_S} = sum_i K(x_S, x_S^(i))`` of the layer's locality (paper Eq. (7)),
    in the units of the bars. With ``reliability_units="count"`` the values are
    the absolute ``K ~= N p(x_S)``: over a count histogram the line is ``K``
    times the bin width (the expected count of a bin), over a density histogram
    ``K / N``. With ``"relative"`` units the values are ``K / max K`` and the
    line's peak is drawn at the height of the tallest bar. ``"auto"`` is
    ``"count"`` when the locality is a kernel and ``"relative"`` otherwise.

    ``relative`` divides the bars and the lines by the tallest of them, so the
    cell spans ``0`` to ``1`` and cells of different features compare on one
    axis; the bars and lines keep their proportions.

    ``fade_outside`` draws the parts of the bars of a numerical feature that lie
    outside the feature values (before the first or after the last one, where no
    curve is computed) faded, with ``outside_alpha``, and with a dashed border.
    """

    def __init__(self, locality: str = "kernel", params: Mapping[str, Any] | None = None) -> None:
        """Store the locality of the density and K lines and the params.

        Args:
            locality: Name of the context locality of the density line and of
                the normalization-factor line.
            params: Overrides of :meth:`default_params`.

        Raises:
            TypeError: If ``locality`` is not a string or ``params`` is not a
                mapping.
            ValueError: If ``params`` holds an unknown name.
        """
        super().__init__(locality, params)

    def default_params(self) -> dict[str, Any]:
        """Return the default style of the distribution.

        Returns:
            The bars (``color``, ``edge_color``, ``bins``: ``None`` for the
            default bins, ``bar_width`` of a category bar), the rug (``rug``,
            ``rug_color``, ``rug_size``), the density line (``pdf``,
            ``pdf_color``, ``pdf_fill``, ``pdf_fill_alpha``), the K line
            (``reliability``, ``reliability_units``, ``reliability_color``,
            ``reliability_fill``, ``reliability_fill_alpha``), ``relative``
            (divide everything by the tallest drawing), ``fade_outside`` and
            ``outside_alpha`` (the bar parts outside the feature values) and
            ``top_space_factor`` (headroom above the tallest bar).
        """
        return {
            "color": "lightgrey",
            "edge_color": "grey",
            "bins": None,
            # Categorical study feature: relative bar width in [0, 1]; < 1 leaves
            # a horizontal gap between adjacent category bars.
            "bar_width": 0.8,
            "rug": True,
            "rug_color": "dimgrey",
            "rug_size": 20.0,  # marker area (points^2) of each per-instance rug tick
            "pdf": False,
            "pdf_color": "darkgreen",  # tie the density curve to the l-PDP palette
            "pdf_fill": True,  # shade the area under the density line
            "pdf_fill_alpha": 0.3,
            "reliability": False,
            "reliability_units": "auto",
            "reliability_color": "darkgreen",
            "reliability_fill": True,  # shade the area under the K line
            "reliability_fill_alpha": 0.3,
            "relative": False,
            "fade_outside": True,
            "outside_alpha": 0.35,  # opacity of the bar parts outside the feature values
            # The tallest bar occupies (1 - top_space_factor) of the height.
            "top_space_factor": 0.05,
        }

    def check(self, context: ExplanationContext) -> None:
        """Raise an error when the layer cannot draw ``context``.

        The bars, the rug and the density line need nothing but the data. The
        K line of a numerical feature needs the layer's locality, and a kernel
        for ``reliability_units="count"``.

        Args:
            context: An explanation context studying one feature.

        Raises:
            ValueError: If ``reliability_units`` is not supported, or the K line
                is drawn while the context has no locality of the layer's name
                or, with ``"count"``, the locality is not a kernel.
        """
        style = self.style()
        units = validate_choice("reliability_units", style["reliability_units"], RELIABILITY_UNITS)
        if not style["reliability"] or feature_kind(context) is not FeatureKind.NUMERICAL:
            return
        super().check(context)
        self._resolve_units(context, units)

    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw the bars, then the density line, the rug and the K line.

        Args:
            context: An explanation context studying one feature.
            panel: The panel to draw on.
            class_selector: Unused: the feature distribution is the same for
                every class.

        Raises:
            ValueError: If ``reliability_units`` is not ``"auto"``,
                ``"count"`` or ``"relative"``, or is ``"count"`` while the
                locality is not a kernel.
        """
        style = self.style()
        units = validate_choice("reliability_units", style["reliability_units"], RELIABILITY_UNITS)
        kind = feature_kind(context)
        column = feature_column(base_dataframe(context), study_feature(context)).to_numpy()
        numerical = kind is FeatureKind.NUMERICAL
        if numerical:
            numeric = np.asarray(column, dtype=float)
            bins = style["bins"] if style["bins"] is not None else _default_bins(numeric)
        else:
            order = categories(context)
            positions = category_positions(column, order)
            numeric = positions[np.isfinite(positions)]
            bins = bar_edges(len(order), float(style["bar_width"]))
        pdf = bool(style["pdf"]) and numerical
        raw_counts, bin_edges = np.histogram(numeric, bins=bins)
        total = float(raw_counts.sum())
        if pdf and total > 0.0:
            heights = raw_counts / (total * np.diff(bin_edges))  # matches density=True bars
        else:
            heights = raw_counts.astype(float)
        pdf_line = self._pdf_line(context, numeric) if pdf else None
        reliability_line = None
        if style["reliability"] and numerical:
            reliability_line = self._reliability_line(
                context, units, heights, bin_edges, total if pdf else None, class_selector
            )
        lines = [line for line in (pdf_line, reliability_line) if line is not None]
        peak = max([finite_max(heights), *(finite_max(y) for _, y in lines)])
        relative = bool(style["relative"]) and peak > 0.0
        scale = 1.0 / peak if relative else 1.0
        studied = None
        if numerical and style["fade_outside"]:
            grid = np.asarray(feature_configuration(context).feature_values, dtype=float)
            if bin_edges[0] < grid.min() or bin_edges[-1] > grid.max():
                studied = (float(grid.min()), float(grid.max()))
        if relative or studied is not None:
            self._draw_bars(panel, bin_edges, heights * scale, studied, style)
        else:
            bar_style = HistogramParameter(
                color=Color.from_name(style["color"]),
                edge_color=Color.from_name(style["edge_color"]),
                density=pdf or None,
            )
            panel.draw(Histogram(list(numeric), bins, bar_style))
        if pdf_line is not None:
            _draw_filled_line(
                pdf_line[0],
                pdf_line[1] * scale,
                Color.from_name(style["pdf_color"]),
                style["pdf_fill"],
                float(style["pdf_fill_alpha"]),
                panel,
            )
        if style["rug"] and numerical:
            panel.draw(
                Rug(
                    list(numeric),
                    y=0.0,
                    params=ScatterParameter(
                        color=Color.from_name(style["rug_color"]),
                        size=float(style["rug_size"]),
                        marker="|",
                    ),
                )
            )
        if reliability_line is not None:
            rel_x, rel_y = reliability_line
            _draw_filled_line(
                rel_x,
                rel_y * scale,
                Color.from_name(style["reliability_color"]),
                style["reliability_fill"],
                float(style["reliability_fill_alpha"]),
                panel,
                linewidth=2.0,
            )
        panel.add_headroom(float(style["top_space_factor"]), peak * scale)

    def _draw_bars(
        self,
        panel: Panel,
        edges: np.ndarray,
        heights: np.ndarray,
        studied: tuple[float, float] | None,
        style: dict[str, Any],
    ) -> None:
        """Draw bars of the given edges and heights, fading the parts outside ``studied``."""
        color = Color.from_name(style["color"])
        edge_color = Color.from_name(style["edge_color"])
        plain = HistogramParameter(color=color, edge_color=edge_color)
        if studied is None:
            panel.draw(_bars(edges, heights, plain))
            return
        lo, hi = studied
        inside = _clip_bars(edges, heights, lo, hi)
        if inside is not None:
            panel.draw(_bars(*inside, plain))
        faded = HistogramParameter(
            color=color.set_opacity(float(style["outside_alpha"])),
            edge_color=edge_color,
            linestyle="--",
        )
        for part in (
            _clip_bars(edges, heights, -np.inf, lo),
            _clip_bars(edges, heights, hi, np.inf),
        ):
            if part is not None:
                panel.draw(_bars(*part, faded))

    def _pdf_line(
        self, context: ExplanationContext, numeric: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the density line ``(x, y)`` at the feature values."""
        grid = np.asarray(feature_configuration(context).feature_values, dtype=float)
        locality = kernel_locality(context, str(self._locality))
        kernel = locality.marginal(0) if isinstance(locality, DegeneratedKernel) else None
        return grid, np.asarray(_kde_curve(numeric, grid, kernel=kernel), dtype=float)

    def _reliability_line(
        self,
        context: ExplanationContext,
        units: str,
        heights: np.ndarray,
        bin_edges: np.ndarray,
        density_total: float | None,
        class_selector: str | int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the K line ``(x, y)`` in the units of the drawn bars.

        ``relative`` values (``K / max K``, in ``[0, 1]``) are scaled so 1
        reaches the tallest bar. ``count`` values (``K ~= N p(x)``) become
        ``K / N`` over a density histogram (``density_total`` is ``N``) and,
        over a count histogram, ``K`` times the width of the bin under ``x``:
        the expected count of that bin.
        """
        units = self._resolve_units(context, units)
        summary = explanation_summary(context, str(self._locality), class_selector)
        rel_x = np.asarray(summary.feature_values(), dtype=float).reshape(-1)
        if units == "relative":
            rel_y = np.asarray(summary.reliability(), dtype=float).reshape(-1)
            return rel_x, rel_y * finite_max(heights)
        rel_y = np.asarray(summary.normalization_factor(), dtype=float).reshape(-1)
        if density_total is not None:
            return rel_x, rel_y / density_total if density_total > 0.0 else rel_y
        widths = np.diff(bin_edges)
        if widths.size == 0:
            return rel_x, rel_y
        bins = np.clip(np.searchsorted(bin_edges, rel_x, side="right") - 1, 0, widths.size - 1)
        return rel_x, rel_y * widths[bins]

    def _resolve_units(self, context: ExplanationContext, units: str) -> str:
        """Return ``"count"`` or ``"relative"``; ``"auto"`` is ``"count"`` for a kernel locality.

        Raises:
            ValueError: If ``units`` is ``"count"`` and the locality is not a
                kernel (``K`` is then no density).
        """
        locality = kernel_locality(context, str(self._locality))
        is_kernel = isinstance(locality, DegeneratedKernel)
        if units == "auto":
            return "count" if is_kernel else "relative"
        if units == "count" and not is_kernel:
            used = (
                f"no {self._locality!r} locality" if locality is None else type(locality).__name__
            )
            raise ValueError(
                f"reliability_units='count' needs the {self._locality!r} locality to be a kernel, "
                f"but feature {study_feature(context)!r} has {used}; use 'relative' or 'auto'"
            )
        return units


def _draw_filled_line(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    color: Color,
    fill: bool,
    fill_alpha: float,
    panel: Panel,
    linewidth: float | None = None,
) -> None:
    """Draw a line, over its shaded area down to ``0`` when ``fill`` is set."""
    xs, ys = list(x), list(y)
    if fill:
        panel.draw(AreaUnderCurve(xs, ys, 0.0, AreaParameter(color=color, alpha=fill_alpha)))
    panel.draw(Line(xs, ys, LineParameter(color=color, linewidth=linewidth)))


def _bars(edges: np.ndarray, heights: np.ndarray, params: HistogramParameter) -> Histogram:
    """Return a histogram with one bar of ``heights[i]`` from ``edges[i]`` to ``edges[i + 1]``."""
    centres = (edges[:-1] + edges[1:]) / 2.0
    return Histogram(list(centres), list(edges), params, weights=list(heights))


def _clip_bars(
    edges: np.ndarray, heights: np.ndarray, lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the parts of the bars within ``[lo, hi]`` as ``(edges, heights)``, if any."""
    clipped = np.clip(edges, lo, hi)
    kept = np.flatnonzero(np.diff(clipped) > 0.0)
    if kept.size == 0:
        return None
    return clipped[kept[0] : kept[-1] + 2], heights[kept[0] : kept[-1] + 1]


def _default_bins(values: np.ndarray) -> list[float] | str:
    """Return the default bin edges of a numerical column, or ``"auto"`` when it has none."""
    try:
        return list(BinLimits.from_default(values.reshape(-1, 1)).limits[0])
    except (ValueError, ZeroDivisionError, OverflowError):
        return "auto"


def _kde_curve(
    data: np.ndarray,
    points: np.ndarray,
    kernel: DegeneratedKernel | None = None,
) -> list[float]:
    """Return the KDE density of ``data`` at each of ``points`` (the feature values).

    The density is :meth:`KDEDistribution.pdfs` of ``data`` with ``kernel``, a
    one-dimensional :class:`DegeneratedKernel`. Without a kernel it uses a
    :class:`GaussianKernel` with :meth:`Bandwidth.from_silverman` (unit
    bandwidth when the data has fewer than two values).
    """
    samples = np.asarray(data, dtype=float).reshape(-1)
    if kernel is None:
        kernel = GaussianKernel(_default_bandwidth(samples))
    density = KDEDistribution(samples.reshape(-1, 1), kernel).pdfs(np.asarray(points, dtype=float))
    return list(density)


def _default_bandwidth(samples: np.ndarray) -> Bandwidth:
    """Return the Silverman bandwidth of ``samples``, or a unit one if degenerate.

    :meth:`Bandwidth.from_silverman` already gives a constant sample the unit
    width; the fallback only covers fewer than two samples.
    """
    try:
        return Bandwidth.from_silverman(samples.reshape(-1, 1))
    except ValueError:
        return Bandwidth.from_value(1.0)
