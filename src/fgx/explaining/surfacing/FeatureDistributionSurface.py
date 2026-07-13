"""Render the 3D prediction-distribution ridgeline of one study feature."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.summarizing import ExplanationSummary
from fgx.explaining.techniquing._shared import merge_params, render_plotter
from fgx.mathing.distributing.Distribution import Distribution
from fgx.visualizing import Color, RidgelinePlot
from fgx.visualizing.elementing.canvasing import Canvas
from fgx.visualizing.elementing.lining.LineParameter import LineParameter
from fgx.visualizing.elementing.pointing.ScatterParameter import ScatterParameter
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter


class FeatureDistributionSurface:
    """Draw the ridgeline of one study feature's prediction distributions.

    For each study-feature value it evaluates the locality-weighted KDE of the
    prediction distribution on a shared prediction grid and renders it as a
    palette-colored area (via ``visualizing.surfacing``); the ground plane shows
    the raw ``(feature, prediction)`` scatter and the locality mean as a dashed
    line. This is the 3D analogue of :class:`FeatureDistributionBox`.
    """

    def default_params(self) -> dict[str, Any]:
        """Return the default ridgeline style."""
        return {
            "palette": "viridis",
            "area_alpha": 0.6,
            "line_color": "darkgreen",
            "line_width": 2.0,
            "scatter_color": "grey",
            "scatter_size": 12.0,
            "scatter_alpha": 0.35,
            "y_points": 200,
            "y_pad": 0.1,
            "n_ridges": 15,
        }

    def render(
        self,
        explanation: FGXplanation,
        summary: ExplanationSummary,
        raw_x: np.ndarray,
        raw_y: np.ndarray,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Render the ridgeline into ``canvas``.

        Args:
            explanation: Single study-feature explanation (scalar predictions;
                reduce classification explanations to one class beforehand).
            summary: Matching summary providing the feature grid and mean curve.
            raw_x: Raw study-feature values for the ground scatter.
            raw_y: Raw prediction values for the ground scatter.
            canvas: A 3D canvas built by ``SurfaceFigureBuilder``.
            backend: ``"matplotlib"`` or ``"plotly"``.
            params: Optional style overrides for ``default_params``.
        """
        style = merge_params(self.default_params(), params)
        all_positions = np.asarray(summary.feature_values(), dtype=float)
        all_distributions = list(explanation.distributions("weighted_kde")._values)
        # A dense study grid would pack the areas into a solid surface; keep a
        # limited number of evenly spaced feature values so the PDFs render as
        # distinct parallel areas (one per studied value).
        indices = _ridge_indices(len(all_positions), style["n_ridges"])
        positions = all_positions[indices]
        y_grid = self._prediction_grid(raw_y, int(style["y_points"]), float(style["y_pad"]))
        # True (un-normalized) densities so peak heights stay comparable across
        # the parallel PDFs.
        z = [
            np.asarray(_pdfs(all_distributions[index], y_grid), dtype=float).tolist()
            for index in indices
        ]

        mean = summary.pdp_curve()
        ridgeline = RidgelinePlot(
            positions=positions.tolist(),
            y_grid=y_grid.tolist(),
            z=z,
            palette=str(style["palette"]),
            scatter=(
                np.asarray(raw_x, dtype=float).tolist(),
                np.asarray(raw_y, dtype=float).tolist(),
            ),
            line=(
                np.asarray(mean.x, dtype=float).tolist(),
                np.asarray(mean.y, dtype=float).tolist(),
            ),
            params=AreaParameter(alpha=float(style["area_alpha"])),
            scatter_params=ScatterParameter(
                color=Color.from_name(str(style["scatter_color"])),
                size=float(style["scatter_size"]),
                alpha=float(style["scatter_alpha"]),
            ),
            line_params=LineParameter(
                color=Color.from_name(str(style["line_color"])),
                linewidth=float(style["line_width"]),
                linestyle="--",
            ),
        )
        render_plotter(ridgeline, canvas, backend)

    @staticmethod
    def _prediction_grid(raw_y: np.ndarray, points: int, pad: float) -> np.ndarray:
        """Return a padded, shared prediction grid covering the raw predictions."""
        values = np.asarray(raw_y, dtype=float)
        lower = float(np.min(values))
        upper = float(np.max(values))
        span = upper - lower
        margin = pad * span if span > 0.0 else (abs(upper) or 1.0) * pad
        return np.linspace(lower - margin, upper + margin, points)


def _ridge_indices(total: int, limit: int | None) -> np.ndarray:
    """Return up to ``limit`` evenly spaced indices into ``range(total)``."""
    if limit is None or total <= limit:
        return np.arange(total)
    return np.unique(np.linspace(0, total - 1, int(limit)).round().astype(int))


def _pdfs(distribution: Distribution, y_grid: np.ndarray) -> np.ndarray:
    """Return the density of ``distribution`` on ``y_grid``.

    A single-class regression cell is stored as a one-key mapping; the enclosed
    distribution is used in that case.
    """
    if isinstance(distribution, dict):
        distribution = next(iter(distribution.values()))
    return distribution.pdfs(y_grid)
