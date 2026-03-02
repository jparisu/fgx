"""Derived weighted 2D scatter plotter with per-point marker sizing."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.d2.primitiving.ScatterDP import Scatter_DP2, ScatterParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class WeightedScatter_DP2(DataPlotter):
    """Scatter plotter where marker size is scaled by per-point weights.

    Args:
        x: 1D x-values.
        y: 1D y-values.
        weights: 1D weights aligned with ``x``/``y``.
        params: ``ScatterParams`` instance or dict that can be converted to one.
        min_weight: Optional lower bound for weight normalization.
        max_weight: Optional upper bound for weight normalization.
        min_markersize: Marker size used for zero-normalized weights.
        max_markersize: Marker size used for one-normalized weights.
    """

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        weights: NDArray[np.floating],
        params: ScatterParams | dict[str, Any],
        *,
        min_weight: float | None = None,
        max_weight: float | None = None,
        min_markersize: float | None = None,
        max_markersize: float | None = None,
    ) -> None:
        """Create a weighted scatter plotter."""
        self.x = as_1d(x)
        self.y = as_1d(y)
        check_1d_xy(self.x, self.y, "WeightedScatter_DP2")

        self.weights = as_1d(weights).astype(float, copy=False)
        if self.weights.shape != self.x.shape:
            raise ValueError(
                "WeightedScatter_DP2: weights must have the same shape as x and y; "
                f"got {self.weights.shape} vs {self.x.shape}."
            )

        if isinstance(params, dict):
            self.params = ScatterParams.from_dict(params)
        else:
            self.params = params.copy()

        self.normalized_weights = self._normalize_weights(self.weights, min_weight=min_weight, max_weight=max_weight)

        default_max_size = 6.0 if self.params.markersize is None else float(self.params.markersize)
        max_size = default_max_size if max_markersize is None else float(max_markersize)
        min_size = max(0.0, 0.25 * max_size) if min_markersize is None else float(min_markersize)

        if max_size < min_size:
            raise ValueError("WeightedScatter_DP2: max_markersize must be >= min_markersize.")

        self.marker_sizes = min_size + self.normalized_weights * (max_size - min_size)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render weighted marker sizes to Matplotlib."""
        kwargs = Scatter_DP2.mpl_scatter_kwargs(self.params, include_label=self._label_active)
        kwargs["s"] = self.marker_sizes**2
        axis.ax.scatter(self.x, self.y, **kwargs)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render weighted marker sizes to Plotly."""
        kwargs = Scatter_DP2.plotly_scatter_kwargs(self.params, include_label=self._label_active)

        marker_cfg: dict[str, Any] = dict(kwargs.get("marker", {}))
        marker_cfg["size"] = self.marker_sizes.tolist()
        kwargs["marker"] = marker_cfg
        kwargs["mode"] = "markers"

        axis.add_trace(go.Scatter(x=self.x, y=self.y, **kwargs))

    @staticmethod
    def _normalize_weights(
        weights: NDArray[np.floating], min_weight: float | None, max_weight: float | None
    ) -> NDArray[np.floating]:
        """Normalize weights into the ``[0, 1]`` range."""
        min_ref = float(np.min(weights)) if min_weight is None else float(min_weight)
        max_ref = float(np.max(weights)) if max_weight is None else float(max_weight)

        if max_ref < min_ref:
            raise ValueError("WeightedScatter_DP2: max_weight must be >= min_weight.")

        if np.isclose(max_ref, min_ref):
            return np.ones_like(weights, dtype=float)

        normalized = (weights - min_ref) / (max_ref - min_ref)
        return np.clip(normalized, 0.0, 1.0)
