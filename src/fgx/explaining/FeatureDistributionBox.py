"""Render the study-feature marginal distribution into a distribution cell."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.coring.summarizing import FeatureKind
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


class FeatureDistributionBox:
    """Draw a histogram (+ rug, + optional PDF) of one study feature.

    Reuses ``visualizing.plotting`` (``DistributionPlot`` + ``RugPlot`` + a KDE
    ``LinePlot``). Numerical features use raw values; categorical features are
    integer-encoded so their category counts render as bars.
    """

    def default_params(self) -> dict[str, Any]:
        """Return the default distribution-box style."""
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
        """Render the distribution of ``values`` into ``canvas``."""
        style = merge_params(self.default_params(), params)
        numeric, bins = self._as_numeric(
            values, feature_kind, style["bins"], float(style["bar_width"])
        )
        pdf = bool(style["pdf"]) and feature_kind is FeatureKind.NUMERICAL
        raw_counts, bin_edges = np.histogram(numeric, bins=bins)
        total = float(raw_counts.sum())
        if pdf and total > 0.0:
            heights = raw_counts / (total * np.diff(bin_edges))  # matches density=True bars
        else:
            heights = raw_counts.astype(float)
        data_max = float(np.max(heights)) if heights.size else 0.0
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
            pdf_range = style["pdf_range"]
            lo = float(pdf_range[0]) if pdf_range is not None else float(np.min(numeric))
            hi = float(pdf_range[1]) if pdf_range is not None else float(np.max(numeric))
            grid, density = _kde_curve(numeric, lo, hi, kernel=style["pdf_kernel"])
            data_max = max(data_max, max(density) if density else 0.0)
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
        if style["rug"] and feature_kind is FeatureKind.NUMERICAL:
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
        if style["reliability"] is not None:
            rel_grid, rel_values = style["reliability"]
            reference = float(np.max(raw_counts)) if pdf is False else 1.0
            scaled = np.asarray(rel_values, dtype=float) * reference
            data_max = max(data_max, float(np.max(scaled)) if scaled.size else 0.0)
            rel_color = Color.from_name(style["reliability_color"])
            rel_x = list(np.asarray(rel_grid, dtype=float))
            if style["reliability_fill"]:
                rel_plot: FilledLinePlot | LinePlot = FilledLinePlot(
                    rel_x,
                    list(scaled),
                    fill_alpha=float(style["reliability_fill_alpha"]),
                    params=LineParameter(color=rel_color, linewidth=2.0),
                )
            else:
                rel_plot = LinePlot(
                    rel_x, list(scaled), LineParameter(color=rel_color, linewidth=2.0)
                )
            render_plotter(rel_plot, canvas, backend)
        self._apply_top_space(canvas, backend, float(style["top_space_factor"]), data_max)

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
            if ymax > 0.0:
                axes.set_ylim(0.0, ymax / (1.0 - top_factor))
        elif isinstance(canvas, PlotlyCanvas) and data_max > 0.0:
            canvas.fig().update_yaxes(range=[0.0, data_max / (1.0 - top_factor)])

    @staticmethod
    def _as_numeric(
        values: Sequence[Any],
        feature_kind: FeatureKind,
        bins: int | Sequence[float] | str,
        bar_width: float = 0.8,
    ) -> tuple[np.ndarray, int | Sequence[float] | str]:
        if feature_kind is FeatureKind.NUMERICAL:
            return np.asarray(values, dtype=float), bins
        # Encode categories to consecutive integer codes in a stable (sorted)
        # order so their positions match the other categorical rows.
        categories = sorted(set(values))
        mapping = {category: index for index, category in enumerate(categories)}
        codes = np.asarray([mapping[value] for value in values], dtype=float)
        # Center each category's bar on its integer code and separate adjacent
        # bars with an (empty) gap bin so the bars render with horizontal space.
        half = 0.5 * bar_width
        edges: list[float] = [-half]
        for position in range(len(categories)):
            edges.append(position + half)
            if position < len(categories) - 1:
                edges.append(position + 1 - half)
        return codes, edges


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
    bandwidth when the data has fewer than two distinct values).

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
    """Return the Silverman bandwidth of ``samples``, or a unit one if degenerate."""
    try:
        return Bandwidth.from_silverman(samples.reshape(-1, 1))
    except ValueError:
        return Bandwidth.from_value(1.0)
