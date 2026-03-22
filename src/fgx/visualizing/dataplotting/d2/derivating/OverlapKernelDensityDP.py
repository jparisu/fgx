"""Derived overlap KDE plotter using the project default kernel per series."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.distributing.sampling import KernelWeightedSamplingDistribution
from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.Kernel import Kernel
from fgx.mathing.kerneling.kerneling import GaussianKernel, create_default_kernel
from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class OverlapKernelDensity_DP2(DataPlotter):
    """Overlay kernel-density curves, one curve per value distribution.

    Each input distribution uses a default Silverman Gaussian kernel unless a
    kernel is explicitly supplied for that series.

    Args:
        values: Sequence of 1D value arrays; each array defines one density.
        params: Shared line style or one style per density.
        weights: Optional sequence of non-negative weights aligned to ``values``.
        kernels: Optional sequence of kernels aligned to ``values``.
        x_values: Optional support grid shared by all curves.
        points: Number of support points when ``x_values`` is omitted.
        padding_sigmas: Support padding in kernel-std units when auto-building support.
        series_mass_mode: ``"unit"`` keeps each density area at 1. ``"relative"``
            scales each density area by that series share of the total input weight.
    """

    def __init__(
        self,
        values: Sequence[NDArray[np.floating]],
        params: LineParams | dict[str, Any] | Sequence[LineParams | dict[str, Any]],
        *,
        weights: Sequence[NDArray[np.floating]] | None = None,
        kernels: Sequence[Kernel | None] | None = None,
        x_values: NDArray[np.floating] | None = None,
        points: int = 180,
        padding_sigmas: float = 4.0,
        series_mass_mode: Literal["unit", "relative"] = "unit",
    ) -> None:
        if points < 2:
            raise ValueError("OverlapKernelDensity_DP2: points must be >= 2")
        if padding_sigmas < 0.0:
            raise ValueError("OverlapKernelDensity_DP2: padding_sigmas must be >= 0")

        self.values, self.weights = self._normalize_values_and_weights(values=values, weights=weights)
        self.params = self._normalize_params(params=params, count=len(self.values))
        self.kernels = self._normalize_kernels(kernels=kernels, values=self.values)
        self.series_mass_mode = self._normalize_series_mass_mode(series_mass_mode)
        self.series_weight_totals = np.asarray([float(np.sum(series_weights)) for series_weights in self.weights], dtype=float)
        self.x_values = self._resolve_support(
            values=self.values,
            kernels=self.kernels,
            x_values=x_values,
            points=points,
            padding_sigmas=padding_sigmas,
        )
        self.densities = self._compute_densities(
            values=self.values,
            weights=self.weights,
            kernels=self.kernels,
            x_values=self.x_values,
            series_weight_totals=self.series_weight_totals,
            series_mass_mode=self.series_mass_mode,
        )

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render overlapping KDE lines to Matplotlib."""
        for density, params in zip(self.densities, self.params):
            axis.ax.plot(
                self.x_values,
                density,
                **Line_DP2.mpl_line_kwargs(params, include_label=self._label_active),
            )

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render overlapping KDE lines to Plotly."""
        for density, params in zip(self.densities, self.params):
            kwargs = Line_DP2.plotly_line_kwargs(params, include_label=self._label_active)
            if not (self._label_active and params.label is not None):
                kwargs["showlegend"] = False
            axis.add_trace(go.Scatter(x=self.x_values, y=density, **kwargs))

    @staticmethod
    def _normalize_values_and_weights(
        values: Sequence[NDArray[np.floating]],
        weights: Sequence[NDArray[np.floating]] | None,
    ) -> tuple[list[NDArray[np.floating]], list[NDArray[np.floating]]]:
        if not values:
            raise ValueError("OverlapKernelDensity_DP2: at least one value series is required")
        if weights is not None and len(weights) != len(values):
            raise ValueError(f"OverlapKernelDensity_DP2: expected {len(values)} weights series, got {len(weights)}")

        normalized_values: list[NDArray[np.floating]] = []
        normalized_weights: list[NDArray[np.floating]] = []

        for idx, series in enumerate(values):
            value_arr = as_1d(series).astype(float, copy=False)
            if value_arr.size == 0:
                raise ValueError(f"OverlapKernelDensity_DP2: values series {idx} is empty")

            if weights is None:
                weight_arr = np.ones(value_arr.shape[0], dtype=float)
            else:
                weight_arr = as_1d(weights[idx]).astype(float, copy=False)
                if weight_arr.shape != value_arr.shape:
                    raise ValueError(
                        "OverlapKernelDensity_DP2: each weights array must match its values shape; "
                        f"series {idx} has {weight_arr.shape} vs {value_arr.shape}"
                    )

            finite_mask = np.isfinite(value_arr) & np.isfinite(weight_arr)
            value_clean = value_arr[finite_mask]
            weight_clean = weight_arr[finite_mask]
            if value_clean.size == 0:
                raise ValueError(f"OverlapKernelDensity_DP2: values series {idx} has no finite data")
            if np.any(weight_clean < 0.0):
                raise ValueError(f"OverlapKernelDensity_DP2: weights series {idx} contains negative values")
            if float(np.sum(weight_clean)) <= 0.0:
                raise ValueError(f"OverlapKernelDensity_DP2: weights series {idx} must have positive total weight")

            normalized_values.append(value_clean)
            normalized_weights.append(weight_clean)

        return normalized_values, normalized_weights

    @staticmethod
    def _normalize_params(
        params: LineParams | dict[str, Any] | Sequence[LineParams | dict[str, Any]],
        count: int,
    ) -> list[LineParams]:
        if isinstance(params, dict):
            shared = LineParams.from_dict(params)
            return [shared.copy() for _ in range(count)]

        if isinstance(params, LineParams):
            return [params.copy() for _ in range(count)]

        normalized: list[LineParams] = []
        for item in params:
            if isinstance(item, dict):
                normalized.append(LineParams.from_dict(item))
            else:
                normalized.append(item.copy())

        if len(normalized) != count:
            raise ValueError(f"OverlapKernelDensity_DP2: expected {count} params entries, got {len(normalized)}")
        return normalized

    @classmethod
    def _normalize_kernels(
        cls,
        kernels: Sequence[Kernel | None] | None,
        values: Sequence[NDArray[np.floating]],
    ) -> list[Kernel]:
        if kernels is not None and len(kernels) != len(values):
            raise ValueError(f"OverlapKernelDensity_DP2: expected {len(values)} kernels, got {len(kernels)}")

        normalized: list[Kernel] = []
        for idx, series in enumerate(values):
            kernel = kernels[idx] if kernels is not None else None
            if kernel is None:
                kernel = cls._build_default_kernel(series)
            normalized.append(cls._ensure_valid_univariate_kernel(kernel, series))
        return normalized

    @staticmethod
    def _normalize_series_mass_mode(series_mass_mode: str) -> Literal["unit", "relative"]:
        if series_mass_mode not in {"unit", "relative"}:
            raise ValueError(
                "OverlapKernelDensity_DP2: series_mass_mode must be either 'unit' or 'relative'"
            )
        return series_mass_mode

    @classmethod
    def _build_default_kernel(cls, values: NDArray[np.floating]) -> Kernel:
        try:
            return create_default_kernel(pd.DataFrame({"value": values}))
        except Exception:
            fallback_bandwidth = cls._fallback_bandwidth(values)
            return GaussianKernel(Bandwidth.build_univariate(fallback_bandwidth))

    @classmethod
    def _ensure_valid_univariate_kernel(cls, kernel: Kernel, values: NDArray[np.floating]) -> Kernel:
        bandwidth = kernel.bandwidth()
        if bandwidth is None:
            return GaussianKernel(Bandwidth.build_univariate(cls._fallback_bandwidth(values)))

        matrix = np.asarray(bandwidth.matrix(), dtype=float)
        if matrix.shape != (1, 1):
            raise ValueError(
                f"OverlapKernelDensity_DP2: kernels must be univariate with a 1x1 bandwidth matrix; got {matrix.shape}"
            )

        variance = float(matrix[0, 0])
        if (not np.isfinite(variance)) or variance <= 0.0:
            return GaussianKernel(Bandwidth.build_univariate(cls._fallback_bandwidth(values)))
        return kernel

    @staticmethod
    def _fallback_bandwidth(values: NDArray[np.floating]) -> float:
        std = float(np.nanstd(values, ddof=0))
        if not np.isfinite(std) or std <= 0.0:
            span = float(np.nanmax(values) - np.nanmin(values))
            std = span / 6.0 if span > 0.0 else 1.0
        n = max(2, int(values.shape[0]))
        estimate = (n ** (-1.0 / 5.0)) * std
        return max(estimate, 1e-6)

    @classmethod
    def _resolve_support(
        cls,
        values: Sequence[NDArray[np.floating]],
        kernels: Sequence[Kernel],
        x_values: NDArray[np.floating] | None,
        points: int,
        padding_sigmas: float,
    ) -> NDArray[np.floating]:
        if x_values is not None:
            support = as_1d(x_values).astype(float, copy=False)
            support = support[np.isfinite(support)]
            if support.size < 2:
                raise ValueError("OverlapKernelDensity_DP2: x_values must contain at least two finite points")
            support.sort()
            return support

        data_min = float(min(np.min(series) for series in values))
        data_max = float(max(np.max(series) for series in values))
        span = max(0.0, data_max - data_min)

        variances = [cls._kernel_bandwidth_variance(kernel) for kernel in kernels]
        max_variance = max(variances) if variances else 0.0
        pad = padding_sigmas * float(np.sqrt(max(0.0, max_variance)))
        if (not np.isfinite(pad)) or pad <= 0.0:
            pad = 0.05 * span if span > 0.0 else 1.0

        left = data_min - pad
        right = data_max + pad
        if not np.isfinite(left) or not np.isfinite(right) or left >= right:
            center = 0.5 * (data_min + data_max)
            left = center - 1.0
            right = center + 1.0

        return np.linspace(left, right, num=points, dtype=float)

    @staticmethod
    def _kernel_bandwidth_variance(kernel: Kernel) -> float:
        bandwidth = kernel.bandwidth()
        if bandwidth is None:
            return 0.0
        matrix = np.asarray(bandwidth.matrix(), dtype=float)
        if matrix.shape != (1, 1):
            return 0.0
        variance = float(matrix[0, 0])
        if not np.isfinite(variance) or variance <= 0.0:
            return 0.0
        return variance

    @staticmethod
    def _compute_densities(
        values: Sequence[NDArray[np.floating]],
        weights: Sequence[NDArray[np.floating]],
        kernels: Sequence[Kernel],
        x_values: NDArray[np.floating],
        series_weight_totals: NDArray[np.floating],
        series_mass_mode: Literal["unit", "relative"],
    ) -> list[NDArray[np.floating]]:
        if series_mass_mode == "relative":
            total_weight = float(np.sum(series_weight_totals))
            density_scales = (
                np.divide(
                    series_weight_totals,
                    total_weight,
                    out=np.zeros_like(series_weight_totals, dtype=float),
                    where=total_weight > 0.0,
                )
            ).tolist()
        else:
            density_scales = [1.0 for _ in values]

        densities: list[NDArray[np.floating]] = []
        for series, series_weights, kernel, density_scale in zip(values, weights, kernels, density_scales):
            kde = KernelWeightedSamplingDistribution(samples=series, weights=series_weights, kernel=kernel)
            pdf = np.asarray(kde.pdf(x_values), dtype=float)
            pdf = np.nan_to_num(pdf, nan=0.0, posinf=0.0, neginf=0.0)
            pdf = np.clip(pdf, 0.0, None)
            if density_scale != 1.0:
                pdf = pdf * float(density_scale)
            densities.append(pdf)
        return densities
