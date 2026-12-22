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

    A numerical feature gets a histogram (the Silverman bins of the marginal
    locality by default) and a rug of one tick per instance; a categorical one
    gets one bar per category at positions ``0 .. gamma - 1``.

    ``pdf`` overlays a density line over the studied grid. It uses the layer's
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
            ``reliability_fill``, ``reliability_fill_alpha``) and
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
            # The tallest bar occupies (1 - top_space_factor) of the height.
            "top_space_factor": 0.05,
        }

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
            bins = style["bins"] if style["bins"] is not None else _silverman_bins(numeric)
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
        data_max = finite_max(heights)
        panel.draw(
            Histogram(
                list(numeric),
                bins,
                HistogramParameter(
                    color=Color.from_name(style["color"]),
                    edge_color=Color.from_name(style["edge_color"]),
                    density=pdf or None,
                ),
            )
        )
        if pdf:
            data_max = max(data_max, self._draw_pdf(context, numeric, style, panel))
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
        if style["reliability"] and numerical:
            rel_x, rel_y = self._reliability_line(
                context, units, heights, bin_edges, total if pdf else None, class_selector
            )
            data_max = max(data_max, finite_max(rel_y))
            _draw_filled_line(
                rel_x,
                rel_y,
                Color.from_name(style["reliability_color"]),
                style["reliability_fill"],
                float(style["reliability_fill_alpha"]),
                panel,
                linewidth=2.0,
            )
        panel.add_headroom(float(style["top_space_factor"]), data_max)

    def _draw_pdf(
        self,
        context: ExplanationContext,
        numeric: np.ndarray,
        style: dict[str, Any],
        panel: Panel,
    ) -> float:
        """Draw the density line over the studied grid and return its peak."""
        grid = np.asarray(feature_configuration(context).feature_values, dtype=float)
        locality = kernel_locality(context, str(self._locality))
        kernel = locality.marginal(0) if isinstance(locality, DegeneratedKernel) else None
        x, density = _kde_curve(numeric, float(grid.min()), float(grid.max()), kernel=kernel)
        _draw_filled_line(
            x,
            density,
            Color.from_name(style["pdf_color"]),
            style["pdf_fill"],
            float(style["pdf_fill_alpha"]),
            panel,
        )
        return finite_max(density)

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


def _silverman_bins(values: np.ndarray) -> list[float] | str:
    """Return the Silverman bin edges of a numerical column, or ``"auto"`` when it has none."""
    try:
        return list(BinLimits.from_silverman_bins(values.reshape(-1, 1)).limits[0])
    except (ValueError, ZeroDivisionError, OverflowError):
        return "auto"


def _kde_curve(
    data: np.ndarray,
    lo: float,
    hi: float,
    n_points: int = 200,
    kernel: DegeneratedKernel | None = None,
) -> tuple[list[float], list[float]]:
    """Return a KDE density curve of ``data`` over ``[lo, hi]``.

    The density is :meth:`KDEDistribution.pdfs` of ``data`` with ``kernel``, a
    one-dimensional :class:`DegeneratedKernel`. Without a kernel it uses a
    :class:`GaussianKernel` with :meth:`Bandwidth.from_silverman` (unit
    bandwidth when the data has fewer than two values).
    """
    samples = np.asarray(data, dtype=float).reshape(-1)
    if kernel is None:
        kernel = GaussianKernel(_default_bandwidth(samples))
    grid = np.linspace(lo, hi, n_points)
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
