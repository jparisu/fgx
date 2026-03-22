from __future__ import annotations

import numpy as np

from fgx.visualizing.dataplotting.d2.derivating import WeightedOpacityAccumulatedArea_DP2


def test_weighted_opacity_accumulated_area_tracks_point_and_segment_opacity() -> None:
    plotter = WeightedOpacityAccumulatedArea_DP2(
        x=np.asarray([0.0, 1.0, 2.0], dtype=float),
        ys=[
            np.asarray([0.2, 0.4, 0.3], dtype=float),
            np.asarray([0.8, 0.6, 0.7], dtype=float),
        ],
        weights=np.asarray([1.0, 0.5, 0.0], dtype=float),
        params=[
            {"color": "blue", "fillcolor": "blue", "fill_alpha": 0.8, "linewidth": 1.0, "label": "neg"},
            {"color": "orange", "fillcolor": "orange", "fill_alpha": 0.8, "linewidth": 1.0, "label": "pos"},
        ],
    )

    np.testing.assert_allclose(plotter.point_opacities, np.asarray([1.0, 0.5, 0.0], dtype=float))
    np.testing.assert_allclose(plotter.segment_opacities, np.asarray([0.75, 0.25], dtype=float))
    np.testing.assert_allclose(np.sum(np.asarray(plotter.ys, dtype=float), axis=0), np.ones(3, dtype=float))


def test_weighted_opacity_accumulated_area_renders_in_matplotlib_and_plotly() -> None:
    plotter = WeightedOpacityAccumulatedArea_DP2(
        x=np.asarray([0.0, 1.0, 2.0], dtype=float),
        ys=[
            np.asarray([0.25, 0.45, 0.35], dtype=float),
            np.asarray([0.75, 0.55, 0.65], dtype=float),
        ],
        weights=np.asarray([1.0, 0.5, 0.25], dtype=float),
        params=[
            {"color": "blue", "fillcolor": "blue", "fill_alpha": 0.7, "linewidth": 1.0, "label": "neg"},
            {"color": "orange", "fillcolor": "orange", "fill_alpha": 0.7, "linewidth": 1.0, "label": "pos"},
        ],
    )

    mpl_axis = plotter.matplotlib_plot()
    assert len(mpl_axis.ax.collections) == 4

    plotly_axis = plotter.plotly_plot()
    assert len(plotly_axis.fig.data) == 8


def test_weighted_opacity_accumulated_area_handles_zero_support() -> None:
    plotter = WeightedOpacityAccumulatedArea_DP2(
        x=np.asarray([0.0, 1.0, 2.0], dtype=float),
        ys=[
            np.asarray([0.3, 0.3, 0.3], dtype=float),
            np.asarray([0.7, 0.7, 0.7], dtype=float),
        ],
        weights=np.zeros(3, dtype=float),
        params=[
            {"color": "blue", "fillcolor": "blue", "fill_alpha": 0.7, "linewidth": 1.0, "label": "neg"},
            {"color": "orange", "fillcolor": "orange", "fill_alpha": 0.7, "linewidth": 1.0, "label": "pos"},
        ],
    )

    np.testing.assert_allclose(plotter.point_opacities, np.zeros(3, dtype=float))
    np.testing.assert_allclose(plotter.segment_opacities, np.zeros(2, dtype=float))

    mpl_axis = plotter.matplotlib_plot()
    assert len(mpl_axis.ax.collections) == 0

    plotly_axis = plotter.plotly_plot()
    assert len(plotly_axis.fig.data) == 0
