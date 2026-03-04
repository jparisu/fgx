"""Derived 2D plotter rendering multiple sigma bands from distributions."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.d2.derivating.AreaBetweenCurvesDP import AreaBetweenCurves_DP2
from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import AreaParams
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class StdSigmaBands_DP2(DataPlotter):
    """Render standard-deviation bands around the weighted mean curve.

    Input distributions are provided per x-value as matrix columns.
    For level ``k`` in ``[1, n_areas]``, the band is:
    ``mean +/- (k * sigma_step * std)``.
    """

    def __init__(
        self,
        x: NDArray[np.floating],
        distributions: NDArray[np.floating],
        *,
        weights: NDArray[np.floating] | None = None,
        n_areas: int = 3,
        sigma_step: float = 1.0,
        opacity_start: float = 0.45,
        opacity_decay: float = 0.65,
        min_opacity: float = 0.05,
        params: AreaParams | dict[str, Any] | None = None,
        plot_boundary_lines: bool = False,
        boundary_line_params: LineParams | dict[str, Any] | None = None,
    ) -> None:
        self.x = as_1d(x).astype(float, copy=False)
        self.distributions = np.asarray(distributions, dtype=float)

        if self.distributions.ndim != 2:
            raise ValueError(
                "StdSigmaBands_DP2 expects distributions shape (n_samples, n_x); "
                f"got {self.distributions.shape}."
            )
        if self.distributions.shape[1] != self.x.shape[0]:
            raise ValueError(
                "StdSigmaBands_DP2 expects distributions columns to match x size; "
                f"got {self.distributions.shape[1]} and {self.x.shape[0]}."
            )
        if n_areas < 1:
            raise ValueError("n_areas must be >= 1.")
        if sigma_step <= 0.0:
            raise ValueError("sigma_step must be > 0.")
        if opacity_start < 0.0:
            raise ValueError("opacity_start must be >= 0.")
        if opacity_decay <= 0.0:
            raise ValueError("opacity_decay must be > 0.")
        if min_opacity < 0.0:
            raise ValueError("min_opacity must be >= 0.")

        if weights is None:
            self.weights = np.ones_like(self.distributions, dtype=float)
        else:
            self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape != self.distributions.shape:
            raise ValueError(
                "weights must match distributions shape; "
                f"got {self.weights.shape} and {self.distributions.shape}."
            )
        if np.any(self.weights < 0.0):
            raise ValueError("weights must be non-negative.")

        if params is None:
            self.params = AreaParams.from_dict({"color": "blue", "fill_alpha": opacity_start, "label": "sigma bands"})
        elif isinstance(params, dict):
            self.params = AreaParams.from_dict(params)
        else:
            self.params = params.copy()

        self.n_areas = int(n_areas)
        self.sigma_step = float(sigma_step)
        self.opacity_start = float(opacity_start)
        self.opacity_decay = float(opacity_decay)
        self.min_opacity = float(min_opacity)
        self.plot_boundary_lines = bool(plot_boundary_lines)

        if boundary_line_params is None:
            self.boundary_line_params = LineParams.from_dict(
                {
                    "color": self.params.color,
                    "linewidth": 1.2,
                    "linestyle": "solid",
                    "alpha": max(0.2, min(1.0, self.opacity_start)),
                }
            )
        elif isinstance(boundary_line_params, dict):
            self.boundary_line_params = LineParams.from_dict(boundary_line_params)
        else:
            self.boundary_line_params = boundary_line_params.copy()

        self.mean, self.std = self._compute_weighted_moments()
        self.band_lowers, self.band_uppers = self._compute_band_curves()
        self.band_opacities = self._compute_band_opacities()

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        for band_idx in self._plot_order():
            area = AreaBetweenCurves_DP2(
                x=self.x,
                y_lower=self.band_lowers[band_idx],
                y_upper=self.band_uppers[band_idx],
                params=self._band_params(band_idx),
            )
            area._matplotlib_plot(axis)
            if self.plot_boundary_lines:
                self._plot_band_boundaries_matplotlib(axis=axis, band_idx=band_idx)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        for band_idx in self._plot_order():
            area = AreaBetweenCurves_DP2(
                x=self.x,
                y_lower=self.band_lowers[band_idx],
                y_upper=self.band_uppers[band_idx],
                params=self._band_params(band_idx),
            )
            area._plotly_plot(axis)
            if self.plot_boundary_lines:
                self._plot_band_boundaries_plotly(axis=axis, band_idx=band_idx)

    def _compute_weighted_moments(self) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        denom = np.sum(self.weights, axis=0)
        mean = np.divide(
            np.sum(self.distributions * self.weights, axis=0),
            denom,
            out=np.zeros(self.x.shape[0], dtype=float),
            where=denom > 0,
        )
        centered = self.distributions - mean[None, :]
        var = np.divide(
            np.sum(self.weights * centered * centered, axis=0),
            denom,
            out=np.zeros(self.x.shape[0], dtype=float),
            where=denom > 0,
        )
        std = np.sqrt(np.maximum(var, 0.0))
        return mean.astype(float), std.astype(float)

    def _compute_band_curves(self) -> tuple[list[NDArray[np.floating]], list[NDArray[np.floating]]]:
        lowers: list[NDArray[np.floating]] = []
        uppers: list[NDArray[np.floating]] = []
        for level in range(1, self.n_areas + 1):
            delta = float(level) * self.sigma_step * self.std
            lowers.append((self.mean - delta).astype(float))
            uppers.append((self.mean + delta).astype(float))
        return lowers, uppers

    def _compute_band_opacities(self) -> list[float]:
        opacities: list[float] = []
        for level in range(1, self.n_areas + 1):
            alpha = self.opacity_start * (self.opacity_decay ** (level - 1))
            opacities.append(float(max(self.min_opacity, alpha)))
        return opacities

    def _plot_order(self) -> list[int]:
        # Outer bands first, inner bands last (inner appears more saturated).
        return list(range(self.n_areas - 1, -1, -1))

    def _band_params(self, band_idx: int) -> AreaParams:
        params = self.params.copy()
        params.fill_alpha = self.band_opacities[band_idx]
        # Area primitive should not draw an outline; optional boundaries are rendered as dedicated lines.
        params.linewidth = 0.0
        # One label total for all areas; put it on innermost area if labels active.
        if not self._label_active:
            params.label = None
        elif band_idx != 0:
            params.label = None
        return params

    def _boundary_params(self, band_idx: int) -> LineParams:
        params = self.boundary_line_params.copy()
        # Match opacity decay across the sigma levels.
        params.alpha = self.band_opacities[band_idx]
        params.label = None
        return params

    def _plot_band_boundaries_matplotlib(self, axis: MatplotlibAxes, band_idx: int) -> None:
        line_params = self._boundary_params(band_idx)
        Line_DP2(x=self.x, y=self.band_lowers[band_idx], params=line_params)._matplotlib_plot(axis)
        Line_DP2(x=self.x, y=self.band_uppers[band_idx], params=line_params)._matplotlib_plot(axis)

    def _plot_band_boundaries_plotly(self, axis: PlotlyAxes, band_idx: int) -> None:
        line_params = self._boundary_params(band_idx)
        Line_DP2(x=self.x, y=self.band_lowers[band_idx], params=line_params)._plotly_plot(axis)
        Line_DP2(x=self.x, y=self.band_uppers[band_idx], params=line_params)._plotly_plot(axis)
