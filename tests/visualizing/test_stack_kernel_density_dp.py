from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing.dataplotting.d2.derivating import StackKernelDensity_DP2


def test_stack_kernel_density_builds_stacked_densities_per_series() -> None:
    values = [
        np.asarray([-2.0, -1.4, -1.0, -0.7, -0.4, -0.1], dtype=float),
        np.asarray([0.3, 0.7, 1.0, 1.2, 1.6, 2.1], dtype=float),
    ]
    params = [
        {"color": "#1f77b4", "fillcolor": "#1f77b4", "label": "A", "linewidth": 1.6, "fill_alpha": 0.35},
        {"color": "#ff7f0e", "fillcolor": "#ff7f0e", "label": "B", "linewidth": 1.6, "fill_alpha": 0.35},
    ]

    plotter = StackKernelDensity_DP2(values=values, params=params, points=96)

    assert plotter.x_values.shape == (96,)
    assert np.all(np.diff(plotter.x_values) > 0.0)
    assert len(plotter.densities) == 2
    assert len(plotter.stacked_densities) == 2
    assert all(d.shape == plotter.x_values.shape for d in plotter.densities)
    assert all(d.shape == plotter.x_values.shape for d in plotter.stacked_densities)
    assert all(np.all(np.isfinite(d)) for d in plotter.densities)
    assert all(np.all(d >= 0.0) for d in plotter.densities)
    np.testing.assert_allclose(plotter.stacked_densities[0], plotter.densities[0])
    np.testing.assert_allclose(plotter.stacked_densities[-1], plotter.densities[0] + plotter.densities[1])

    masses = np.asarray([float(np.trapezoid(density, plotter.x_values)) for density in plotter.densities], dtype=float)
    assert np.all(masses > 0.5)
    np.testing.assert_allclose(masses, np.full(2, masses[0], dtype=float), atol=1e-6)


def test_stack_kernel_density_renders_in_matplotlib_and_plotly() -> None:
    values = [
        np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=float),
        np.asarray([0.2, 0.5, 0.8, 1.2, 1.5], dtype=float),
    ]
    plotter = StackKernelDensity_DP2(
        values=values,
        params=[
            {"color": "blue", "fillcolor": "blue", "label": "neg", "linewidth": 1.8, "fill_alpha": 0.3},
            {"color": "orange", "fillcolor": "orange", "label": "pos", "linewidth": 1.8, "fill_alpha": 0.3},
        ],
        points=72,
    )

    mpl_axis = plotter.matplotlib_plot()
    assert len(mpl_axis.ax.lines) == 2
    assert len(mpl_axis.ax.collections) >= 2

    plotly_axis = plotter.plotly_plot()
    assert len(plotly_axis.fig.data) == 2
    assert plotly_axis.fig.data[0].fill == "tozeroy"
    assert plotly_axis.fig.data[1].fill == "tonexty"


def test_stack_kernel_density_rejects_mismatched_weights() -> None:
    with pytest.raises(ValueError, match="weights array must match"):
        StackKernelDensity_DP2(
            values=[np.asarray([0.0, 1.0], dtype=float)],
            weights=[np.asarray([1.0], dtype=float)],
            params={"color": "gray", "fillcolor": "gray"},
        )
