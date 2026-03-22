from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing.dataplotting.d2.derivating import OverlapKernelDensity_DP2


def test_overlap_kernel_density_builds_density_per_series() -> None:
    values = [
        np.asarray([-2.0, -1.4, -1.0, -0.7, -0.4, -0.1], dtype=float),
        np.asarray([0.3, 0.7, 1.0, 1.2, 1.6, 2.1], dtype=float),
    ]
    params = [
        {"color": "#1f77b4", "label": "A", "linewidth": 1.8},
        {"color": "#ff7f0e", "label": "B", "linewidth": 1.8},
    ]

    plotter = OverlapKernelDensity_DP2(values=values, params=params, points=96)

    assert plotter.x_values.shape == (96,)
    assert np.all(np.diff(plotter.x_values) > 0.0)
    assert len(plotter.densities) == 2
    assert all(d.shape == plotter.x_values.shape for d in plotter.densities)
    assert all(np.all(np.isfinite(d)) for d in plotter.densities)
    assert all(np.all(d >= 0.0) for d in plotter.densities)
    areas = [float(np.trapezoid(density, plotter.x_values)) for density in plotter.densities]
    np.testing.assert_allclose(areas, [areas[0], areas[0]], atol=5e-2)


def test_overlap_kernel_density_can_scale_series_area_by_relative_weight() -> None:
    values = [
        np.asarray([-2.0, -1.0, -0.5], dtype=float),
        np.asarray([1.0], dtype=float),
    ]
    plotter = OverlapKernelDensity_DP2(
        values=values,
        params=[
            {"color": "#1f77b4", "label": "major"},
            {"color": "#ff7f0e", "label": "minor"},
        ],
        points=256,
        padding_sigmas=8.0,
        series_mass_mode="relative",
    )

    areas = np.asarray([float(np.trapezoid(density, plotter.x_values)) for density in plotter.densities], dtype=float)
    normalized_areas = areas / float(np.sum(areas))
    np.testing.assert_allclose(normalized_areas, np.asarray([0.75, 0.25], dtype=float), atol=5e-2)


def test_overlap_kernel_density_renders_in_matplotlib_and_plotly() -> None:
    values = [
        np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=float),
        np.asarray([0.2, 0.5, 0.8, 1.2, 1.5], dtype=float),
    ]
    plotter = OverlapKernelDensity_DP2(
        values=values,
        params=[
            {"color": "blue", "label": "neg", "linewidth": 2.0},
            {"color": "orange", "label": "pos", "linewidth": 2.0},
        ],
        points=72,
    )

    mpl_axis = plotter.matplotlib_plot()
    assert len(mpl_axis.ax.lines) == 2

    plotly_axis = plotter.plotly_plot()
    assert len(plotly_axis.fig.data) == 2


def test_overlap_kernel_density_rejects_mismatched_weights() -> None:
    with pytest.raises(ValueError, match="weights array must match"):
        OverlapKernelDensity_DP2(
            values=[np.asarray([0.0, 1.0], dtype=float)],
            weights=[np.asarray([1.0], dtype=float)],
            params={"color": "gray"},
        )


def test_overlap_kernel_density_rejects_unknown_series_mass_mode() -> None:
    with pytest.raises(ValueError, match="series_mass_mode"):
        OverlapKernelDensity_DP2(
            values=[np.asarray([0.0, 1.0], dtype=float)],
            params={"color": "gray"},
            series_mass_mode="unknown",
        )
