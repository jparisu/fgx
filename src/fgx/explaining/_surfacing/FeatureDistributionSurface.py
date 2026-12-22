"""Render the 3D prediction-distribution ridgeline of one study feature."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.coring.FGXplanation import FGXplanation
from fgx.explaining._shared import BACKENDS, finite_max, validate_choice
from fgx.explaining.summarizing import ExplanationSummary1D
from fgx.mathing.distributing.sampling import WeightedKDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel
from fgx.visualizing import Color
from fgx.visualizing._surfacing import RidgelinePlot
from fgx.visualizing.elementing.lining.LineParameter import LineParameter
from fgx.visualizing.elementing.paneling import Panel
from fgx.visualizing.elementing.pointing.ScatterParameter import ScatterParameter
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter


class FeatureDistributionSurface:
    """Draw the ridgeline of one study feature's prediction distributions.

    For each study-feature value it evaluates the locality-weighted KDE of the
    prediction distribution on a shared prediction grid and renders it as a
    palette-colored area (via ``visualizing._surfacing``); the ground plane shows
    the raw ``(feature, prediction)`` scatter and the locality mean as a dashed
    line. This is the 3D analogue of the distribution layer.

    A feature value that no instance supports (its locality weights are all
    zero, e.g. an empty m-PDP bin) has no prediction distribution: it gets no
    ridge, and the mean line has a gap there.
    """

    def default_params(self) -> dict[str, Any]:
        """Return the default ridgeline style."""
        return {
            "palette": "viridis",
            "area_alpha": 0.6,
            # Per-ridge PDF outline (the curve on top of each filled area). Its
            # color always follows the palette; only width/opacity are styled here.
            "outline_width": 1.5,
            "outline_alpha": 1.0,
            "line_color": "darkgreen",
            "line_width": 2.0,
            "scatter_color": "grey",
            "scatter_size": 12.0,
            "scatter_alpha": 0.35,
            "y_points": 200,
            "y_pad": 0.1,
            "n_ridges": 15,
            # Scale each PDF's area by its normalization factor K (the max-K value
            # keeps integral 1, the rest shrink in proportion).
            "scale_by_reliability": True,
            # Back-wall curtain of the normalization factor K over the feature.
            "show_wall": True,
            "wall_alpha": 0.3,
            "wall_color": "darkgreen",
            "wall_line_width": 1.0,
            # y (prediction) coordinate of the wall; None -> this plot's own
            # prediction-grid max. Pass a shared value so the wall sits on the
            # common back plane when several plots share the prediction axis.
            "wall_y": None,
            # z value that K=1 maps to on the wall; None -> this plot's tallest
            # ridge. Pass a shared value to make several plots' walls comparable.
            "wall_scale": None,
            # Markers at each sampled feature value on the wall curtain.
            "show_feature_points": False,
            "feature_point_size": 18.0,
            "feature_point_color": "darkgreen",
            "feature_point_alpha": 1.0,
        }

    def render(
        self,
        explanation: FGXplanation,
        summary: ExplanationSummary1D,
        raw_x: np.ndarray,
        raw_y: np.ndarray,
        canvas: Panel,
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
        validate_choice("backend", backend, BACKENDS)
        style = {**self.default_params(), **(params or {})}
        all_positions = np.asarray(summary.feature_values(), dtype=float)
        # Normalization factor K(x_S) in [0, 1] (locality mass, max scaled to 1).
        reliability = np.asarray(summary.reliability(), dtype=float)
        # A dense study grid would pack the areas into a solid surface; keep a
        # limited number of evenly spaced feature values so the PDFs render as
        # distinct parallel areas (one per studied value). Values without any
        # supporting instance have no distribution and get no ridge.
        indices = _ridge_indices(len(all_positions), style["n_ridges"])
        indices = indices[np.asarray(summary.normalization_factor())[indices] > 0.0]
        positions = all_positions[indices]
        distributions = _ridge_distributions(explanation, indices)
        y_grid = self._prediction_grid(raw_y, int(style["y_points"]), float(style["y_pad"]))
        # Each weighted-KDE PDF integrates to 1; scaling by K makes its area equal
        # to the normalization factor, so poorly supported feature values shrink
        # while the best-supported one keeps a unit area.
        z = []
        for distribution, index in zip(distributions, indices, strict=True):
            pdf = np.asarray(distribution.pdfs(y_grid), dtype=float)
            if style["scale_by_reliability"]:
                pdf = pdf * float(reliability[index])
            z.append(pdf.tolist())

        wall = None
        wall_points = None
        if style["show_wall"]:
            # The K profile over the whole feature, scaled so K=1 maps to wall_scale
            # (default this plot's tallest ridge). Passing a shared wall_scale makes
            # several plots' walls directly comparable on a shared z-axis.
            z_peak = max((finite_max(row) for row in z if row), default=0.0)
            scale = float(style["wall_scale"]) if style["wall_scale"] is not None else z_peak
            wall = (all_positions.tolist(), (reliability * scale).tolist())
            if style["show_feature_points"]:
                wall_points = (positions.tolist(), (reliability[indices] * scale).tolist())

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
            wall=wall,
            wall_alpha=float(style["wall_alpha"]),
            wall_y=(float(style["wall_y"]) if style["wall_y"] is not None else None),
            wall_points=wall_points,
            params=AreaParameter(alpha=float(style["area_alpha"])),
            outline_params=LineParameter(
                linewidth=float(style["outline_width"]),
                alpha=float(style["outline_alpha"]),
            ),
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
            wall_params=LineParameter(
                color=Color.from_name(str(style["wall_color"])),
                linewidth=float(style["wall_line_width"]),
            ),
            wall_point_params=ScatterParameter(
                color=Color.from_name(str(style["feature_point_color"])),
                size=float(style["feature_point_size"]),
                alpha=float(style["feature_point_alpha"]),
            ),
        )
        canvas.draw(ridgeline)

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


def _ridge_distributions(
    explanation: FGXplanation, indices: np.ndarray
) -> list[WeightedKDEDistribution]:
    """Return the weighted-KDE prediction distribution of the selected grid values.

    Only the ridges that are drawn are built (each needs a positive weight).
    Each one is the locality-weighted KDE of the ICE predictions at its
    study-feature value. A classification explanation that was not reduced to
    one class beforehand uses its first class.

    Args:
        explanation: Single study-feature explanation (grid ``[feature,
            dataset_index]``).
        indices: Positions of the selected study-feature values.

    Returns:
        One distribution per selected value, in ``indices`` order.
    """
    if indices.size == 0:
        return []
    scalar = explanation.for_class(0)
    return [_weighted_kde(scalar.for_grid_point(int(index))) for index in indices]


def _weighted_kde(grid_point: FGXplanation) -> WeightedKDEDistribution:
    """Return the weighted KDE of the predictions of one study-grid point.

    The kernel is a normalized Gaussian (the density integrates to 1) with
    Silverman's width; a constant or single prediction gets the width ``1.0``.
    """
    samples = np.asarray(grid_point.predictions._values, dtype=float).reshape(-1, 1)
    weights = np.asarray(grid_point.weights._values, dtype=float)
    if samples.shape[0] < 2:
        bandwidth = Bandwidth.from_widths(np.ones(1))
    else:
        bandwidth = Bandwidth.from_silverman(samples)
    return WeightedKDEDistribution(
        samples=samples, kernel=NormalizedGaussianKernel(bandwidth), weights=weights
    )
