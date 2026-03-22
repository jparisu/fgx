"""Derived stacked KDE plotter using the project default kernel per series."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal
from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.kerneling.Kernel import Kernel
from fgx.visualizing.dataplotting.d2.derivating.OverlapKernelDensityDP import OverlapKernelDensity_DP2
from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import Area_DP2, AreaParams
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class StackKernelDensity_DP2(DataPlotter):
    """Stack kernel-density areas, one density per value distribution.

    Each input distribution uses a default Silverman Gaussian kernel unless a
    kernel is explicitly supplied for that series.

    Args:
        values: Sequence of 1D value arrays; each array defines one density.
        params: Shared area style or one style per density.
        weights: Optional sequence of non-negative weights aligned to ``values``.
        kernels: Optional sequence of kernels aligned to ``values``.
        x_values: Optional support grid shared by all densities.
        points: Number of support points when ``x_values`` is omitted.
        padding_sigmas: Support padding in kernel-std units when auto-building support.
        series_mass_mode: ``"unit"`` keeps each density area at 1. ``"relative"``
            scales each density area by that series share of the total input weight.
    """

    def __init__(
        self,
        values: Sequence[NDArray[np.floating]],
        params: AreaParams | dict[str, Any] | Sequence[AreaParams | dict[str, Any]],
        *,
        weights: Sequence[NDArray[np.floating]] | None = None,
        kernels: Sequence[Kernel | None] | None = None,
        x_values: NDArray[np.floating] | None = None,
        points: int = 180,
        padding_sigmas: float = 4.0,
        series_mass_mode: Literal["unit", "relative"] = "unit",
    ) -> None:
        if points < 2:
            raise ValueError("StackKernelDensity_DP2: points must be >= 2")
        if padding_sigmas < 0.0:
            raise ValueError("StackKernelDensity_DP2: padding_sigmas must be >= 0")

        self.values, self.weights = OverlapKernelDensity_DP2._normalize_values_and_weights(
            values=values,
            weights=weights,
        )
        self.params = self._normalize_params(params=params, count=len(self.values))
        self.kernels = OverlapKernelDensity_DP2._normalize_kernels(kernels=kernels, values=self.values)
        self.series_mass_mode = OverlapKernelDensity_DP2._normalize_series_mass_mode(series_mass_mode)
        self.series_weight_totals = np.asarray([float(np.sum(series_weights)) for series_weights in self.weights], dtype=float)
        self.x_values = OverlapKernelDensity_DP2._resolve_support(
            values=self.values,
            kernels=self.kernels,
            x_values=x_values,
            points=points,
            padding_sigmas=padding_sigmas,
        )
        self.densities = OverlapKernelDensity_DP2._compute_densities(
            values=self.values,
            weights=self.weights,
            kernels=self.kernels,
            x_values=self.x_values,
            series_weight_totals=self.series_weight_totals,
            series_mass_mode=self.series_mass_mode,
        )
        self.stacked_densities = self._stack_densities(self.densities)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render stacked KDE areas to Matplotlib."""
        bottom = np.zeros_like(self.x_values, dtype=float)
        for top, params in zip(self.stacked_densities, self.params):
            axis.ax.fill_between(
                self.x_values,
                bottom,
                top,
                **Area_DP2.mpl_fill_kwargs(params, include_label=self._label_active),
            )
            line_kwargs = Line_DP2.mpl_line_kwargs(params, include_label=False)
            if line_kwargs:
                axis.ax.plot(self.x_values, top, **line_kwargs)
            bottom = top

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render stacked KDE areas to Plotly using ``tozeroy``/``tonexty`` fill."""
        for idx, (top, params) in enumerate(zip(self.stacked_densities, self.params)):
            kwargs = Area_DP2.plotly_area_kwargs(params, include_label=self._label_active)
            if not (self._label_active and params.label is not None):
                kwargs["showlegend"] = False

            axis.add_trace(
                go.Scatter(
                    x=self.x_values,
                    y=top,
                    fill="tozeroy" if idx == 0 else "tonexty",
                    **kwargs,
                )
            )

    @staticmethod
    def _normalize_params(
        params: AreaParams | dict[str, Any] | Sequence[AreaParams | dict[str, Any]],
        count: int,
    ) -> list[AreaParams]:
        if isinstance(params, dict):
            shared = AreaParams.from_dict(params)
            return [shared.copy() for _ in range(count)]

        if isinstance(params, AreaParams):
            return [params.copy() for _ in range(count)]

        normalized: list[AreaParams] = []
        for item in params:
            if isinstance(item, dict):
                normalized.append(AreaParams.from_dict(item))
            else:
                normalized.append(item.copy())

        if len(normalized) != count:
            raise ValueError(f"StackKernelDensity_DP2: expected {count} params entries, got {len(normalized)}")
        return normalized

    @staticmethod
    def _stack_densities(densities: Sequence[NDArray[np.floating]]) -> list[NDArray[np.floating]]:
        current = None
        stacked: list[NDArray[np.floating]] = []
        for density in densities:
            layer = np.asarray(density, dtype=float)
            if current is None:
                current = np.zeros_like(layer, dtype=float)
            current = current + layer
            stacked.append(current.copy())
        return stacked
