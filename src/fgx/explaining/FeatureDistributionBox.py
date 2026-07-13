"""Render the study-feature marginal distribution into a distribution cell."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.coring.summarizing import FeatureKind
from fgx.explaining.techniquing._shared import merge_params, render_plotter
from fgx.visualizing import (
    Color,
    DistributionPlot,
    HistogramParameter,
    LineParameter,
    LinePlot,
    RugPlot,
    ScatterParameter,
)
from fgx.visualizing.elementing.canvasing import Canvas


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
            "bins": "auto",
            "pdf": False,
            "pdf_color": "black",
            "reliability": None,  # optional (x, values) tuple for a l-PDP K line
            "reliability_color": "darkgreen",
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
        numeric, bins = self._as_numeric(values, feature_kind, style["bins"])
        pdf = bool(style["pdf"]) and feature_kind is FeatureKind.NUMERICAL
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
            grid, density = _kde_curve(numeric)
            render_plotter(
                LinePlot(grid, density, LineParameter(color=Color.from_name(style["pdf_color"]))),
                canvas,
                backend,
            )
        if style["rug"] and feature_kind is FeatureKind.NUMERICAL:
            rug = RugPlot(
                list(numeric),
                y=0.0,
                params=ScatterParameter(color=Color.from_name(style["rug_color"])),
            )
            render_plotter(rug, canvas, backend)
        if style["reliability"] is not None:
            grid, values = style["reliability"]
            reference = float(np.max(np.histogram(numeric, bins=bins)[0])) if pdf is False else 1.0
            scaled = np.asarray(values, dtype=float) * reference
            render_plotter(
                LinePlot(
                    list(np.asarray(grid, dtype=float)),
                    list(scaled),
                    LineParameter(color=Color.from_name(style["reliability_color"]), linewidth=2.0),
                ),
                canvas,
                backend,
            )

    @staticmethod
    def _as_numeric(
        values: Sequence[Any],
        feature_kind: FeatureKind,
        bins: int | Sequence[float] | str,
    ) -> tuple[np.ndarray, int | Sequence[float] | str]:
        if feature_kind is FeatureKind.NUMERICAL:
            return np.asarray(values, dtype=float), bins
        categories = list(dict.fromkeys(values))
        mapping = {category: index for index, category in enumerate(categories)}
        codes = np.asarray([mapping[value] for value in values], dtype=float)
        return codes, len(categories)


def _kde_curve(data: np.ndarray, n_points: int = 200) -> tuple[list[float], list[float]]:
    """Return a Silverman-bandwidth Gaussian KDE density curve for ``data``."""
    samples = np.asarray(data, dtype=float)
    n = samples.size
    sigma = float(np.std(samples)) or 1.0
    bandwidth = 1.06 * sigma * n ** (-1.0 / 5.0)
    grid = np.linspace(float(samples.min()), float(samples.max()), n_points)
    diffs = (grid[:, None] - samples[None, :]) / bandwidth
    density = np.exp(-0.5 * diffs**2).sum(axis=1) / (n * bandwidth * np.sqrt(2.0 * np.pi))
    return list(grid), list(density)
