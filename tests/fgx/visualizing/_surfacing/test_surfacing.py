"""Unit tests for the 3D surfacing primitives and the ridgeline composite."""

from __future__ import annotations

from collections.abc import Iterator
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fgx.visualizing import Color, MatplotlibPanel, PlotlyPanel  # noqa: E402
from fgx.visualizing._surfacing import (  # noqa: E402
    Line3D,
    RidgeArea,
    RidgelinePlot,
    Scatter3D,
    SurfaceFigureBuilder,
    WallArea,
)
from fgx.visualizing.elementing.lining.LineParameter import LineParameter  # noqa: E402
from fgx.visualizing.elementing.pointing.ScatterParameter import ScatterParameter  # noqa: E402
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter  # noqa: E402

Y = [0.0, 1.0, 2.0, 3.0]
Z = [0.0, 0.5, 0.5, 0.0]
NAN = float("nan")


@pytest.fixture
def mpl3d_panel() -> Iterator[MatplotlibPanel]:
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    try:
        yield MatplotlibPanel(axes)
    finally:
        plt.close(figure)


# ---------------------------------------------------------------------------
# SurfaceFigureBuilder
# ---------------------------------------------------------------------------


def test_surface_builder_matplotlib_is_3d() -> None:
    panel = SurfaceFigureBuilder().build("matplotlib")
    assert isinstance(panel, MatplotlibPanel)
    assert hasattr(panel.ax(), "get_zlim")
    plt.close(panel.ax().get_figure())


def test_surface_builder_plotly_returns_figure(go: ModuleType) -> None:
    panel = SurfaceFigureBuilder().build("plotly")
    assert isinstance(panel, PlotlyPanel)
    assert panel.fig().layout.width is None


def test_surface_builder_plotly_figsize_in_pixels(go: ModuleType) -> None:
    panel = SurfaceFigureBuilder().build("plotly", figsize=(6.0, 4.5))
    assert isinstance(panel, PlotlyPanel)
    assert (panel.fig().layout.width, panel.fig().layout.height) == (600, 450)


def test_surface_builder_matplotlib_figsize() -> None:
    panel = SurfaceFigureBuilder().build("matplotlib", figsize=(6.0, 4.5))
    assert isinstance(panel, MatplotlibPanel)
    assert tuple(panel.figure().get_size_inches()) == (6.0, 4.5)
    plt.close(panel.figure())


def test_surface_builder_set_labels_matplotlib() -> None:
    builder = SurfaceFigureBuilder()
    panel = builder.build("matplotlib")
    builder.set_labels(panel, "matplotlib", "x1", "prediction", "probability")
    assert panel.ax().get_xlabel() == "x1"
    assert panel.ax().get_zlabel() == "probability"
    plt.close(panel.ax().get_figure())


def test_surface_builder_set_labels_plotly(go: ModuleType) -> None:
    builder = SurfaceFigureBuilder()
    panel = builder.build("plotly")
    builder.set_labels(panel, "plotly", "x1", "prediction", "probability")
    assert panel.fig().layout.scene.xaxis.title.text == "x1"


def test_surface_builder_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError):
        SurfaceFigureBuilder().build("svg")


# ---------------------------------------------------------------------------
# RidgeArea
# ---------------------------------------------------------------------------


def test_ridge_area_matplotlib_adds_collection(mpl3d_panel: MatplotlibPanel) -> None:
    RidgeArea(1.0, Y, Z, params=AreaParameter(color=Color.from_name("teal"), alpha=0.5))
    RidgeArea(1.0, Y, Z).render_matplotlib(mpl3d_panel)
    assert len(mpl3d_panel.ax().collections) == 1


def test_ridge_area_plotly_adds_mesh(plotly_panel: PlotlyPanel) -> None:
    params = AreaParameter(color=Color.from_name("teal"), alpha=0.5)
    RidgeArea(2.0, Y, Z, params=params).render_plotly(plotly_panel)
    assert plotly_panel.fig().data[0].type == "mesh3d"


def test_ridge_area_single_point_edge_case(mpl3d_panel: MatplotlibPanel) -> None:
    RidgeArea(0.0, [1.0], [0.2]).render_matplotlib(mpl3d_panel)
    assert len(mpl3d_panel.ax().collections) == 1


def test_ridge_area_nan_is_a_gap_on_both_backends(
    mpl3d_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    area = RidgeArea(1.0, [0.0, 1.0, 2.0, 3.0, 4.0], [0.1, 0.2, NAN, 0.2, 0.1])
    area.render_matplotlib(mpl3d_panel)
    area.render_plotly(plotly_panel)
    mpl3d_panel.figure().canvas.draw()  # 3D polygons are projected at draw time
    assert len(mpl3d_panel.ax().collections[0].get_paths()) == 2
    mesh = plotly_panel.fig().data[0]
    assert np.all(np.isfinite(np.asarray(mesh.z, dtype=float)))
    assert len(mesh.i) == 4  # two quads, two triangles each; none across the gap


def test_ridge_area_all_nan_draws_nothing_on_matplotlib(mpl3d_panel: MatplotlibPanel) -> None:
    RidgeArea(1.0, [0.0, 1.0], [NAN, NAN]).render_matplotlib(mpl3d_panel)
    assert len(mpl3d_panel.ax().collections) == 0


def test_ridge_area_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        RidgeArea(0.0, [0.0, 1.0], [0.0])


# ---------------------------------------------------------------------------
# WallArea
# ---------------------------------------------------------------------------


def test_wall_area_matplotlib_adds_collection(mpl3d_panel: MatplotlibPanel) -> None:
    WallArea([0.0, 1.0, 2.0], Z[:3], y_position=3.0).render_matplotlib(mpl3d_panel)
    assert len(mpl3d_panel.ax().collections) == 1


def test_wall_area_plotly_adds_mesh(plotly_panel: PlotlyPanel) -> None:
    params = AreaParameter(color=Color.from_name("darkgreen"), alpha=0.3)
    WallArea([0.0, 1.0, 2.0], Z[:3], y_position=3.0, params=params).render_plotly(plotly_panel)
    assert plotly_panel.fig().data[0].type == "mesh3d"


def test_wall_area_nan_is_a_gap_on_both_backends(
    mpl3d_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    area = WallArea([0.0, 1.0, 2.0, 3.0], [0.1, NAN, 0.2, 0.3], y_position=2.0)
    area.render_matplotlib(mpl3d_panel)
    area.render_plotly(plotly_panel)
    mpl3d_panel.figure().canvas.draw()  # 3D polygons are projected at draw time
    assert len(mpl3d_panel.ax().collections[0].get_paths()) == 2
    mesh = plotly_panel.fig().data[0]
    assert set(np.asarray(mesh.y, dtype=float).tolist()) == {2.0}
    assert len(mesh.i) == 2  # only the quad between x = 2 and x = 3


def test_wall_area_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        WallArea([0.0, 1.0], [0.0], y_position=0.0)


# ---------------------------------------------------------------------------
# Line3D
# ---------------------------------------------------------------------------


def test_line3d_matplotlib(mpl3d_panel: MatplotlibPanel) -> None:
    Line3D([0.0, 1.0], [0.0, 1.0], [0.0, 1.0]).render_matplotlib(mpl3d_panel)
    assert len(mpl3d_panel.ax().lines) == 1


def test_line3d_plotly_dashed(plotly_panel: PlotlyPanel) -> None:
    Line3D([0.0, 1.0], [0.0, 1.0], [0.0, 0.0], params=LineParameter(linestyle="--")).render_plotly(
        plotly_panel
    )
    trace = plotly_panel.fig().data[0]
    assert trace.type == "scatter3d"
    assert trace.line.dash == "dash"


def test_line3d_empty_edge_case(mpl3d_panel: MatplotlibPanel) -> None:
    Line3D([], [], []).render_matplotlib(mpl3d_panel)
    assert len(mpl3d_panel.ax().lines) == 1


def test_line3d_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        Line3D([0.0, 1.0], [0.0], [0.0, 1.0])


# ---------------------------------------------------------------------------
# Scatter3D
# ---------------------------------------------------------------------------


def test_scatter3d_matplotlib(mpl3d_panel: MatplotlibPanel) -> None:
    Scatter3D([0.0, 1.0], [0.0, 1.0], [0.0, 0.0]).render_matplotlib(mpl3d_panel)
    assert len(mpl3d_panel.ax().collections) == 1


def test_scatter3d_plotly(plotly_panel: PlotlyPanel) -> None:
    Scatter3D(
        [0.0, 1.0], [0.0, 1.0], [0.0, 0.0], params=ScatterParameter(color=Color.from_name("grey"))
    ).render_plotly(plotly_panel)
    assert plotly_panel.fig().data[0].mode == "markers"


def test_scatter3d_single_point(plotly_panel: PlotlyPanel) -> None:
    Scatter3D([0.0], [0.0], [0.0]).render_plotly(plotly_panel)
    assert len(plotly_panel.fig().data) == 1


def test_scatter3d_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        Scatter3D([0.0, 1.0], [0.0, 1.0], [0.0])


# ---------------------------------------------------------------------------
# RidgelinePlot
# ---------------------------------------------------------------------------

POSITIONS = [0.0, 1.0, 2.0]
ZMATRIX = [[0.0, 0.4, 0.0], [0.0, 0.6, 0.0], [0.0, 0.3, 0.0]]
YGRID = [-1.0, 0.0, 1.0]


def test_ridgeline_matplotlib_area_and_outline_per_ridge(mpl3d_panel: MatplotlibPanel) -> None:
    RidgelinePlot(POSITIONS, YGRID, ZMATRIX).render_matplotlib(mpl3d_panel)
    # one Poly3DCollection per ridge, one outline line per ridge.
    assert len(mpl3d_panel.ax().collections) == len(POSITIONS)
    assert len(mpl3d_panel.ax().lines) == len(POSITIONS)


def test_ridgeline_with_ground_layers_matplotlib(mpl3d_panel: MatplotlibPanel) -> None:
    RidgelinePlot(
        POSITIONS,
        YGRID,
        ZMATRIX,
        scatter=([0.0, 1.0, 2.0], [0.1, 0.2, 0.1]),
        line=(POSITIONS, [0.0, 0.1, 0.0]),
    ).render_matplotlib(mpl3d_panel)
    # ridge areas + ground scatter collection.
    assert len(mpl3d_panel.ax().collections) == len(POSITIONS) + 1
    # ridge outlines + ground line.
    assert len(mpl3d_panel.ax().lines) == len(POSITIONS) + 1


def test_ridgeline_wall_adds_area_and_line(mpl3d_panel: MatplotlibPanel) -> None:
    RidgelinePlot(POSITIONS, YGRID, ZMATRIX, wall=(POSITIONS, [0.1, 0.3, 0.2])).render_matplotlib(
        mpl3d_panel
    )
    # ridge areas + one wall area; ridge outlines + one wall line.
    assert len(mpl3d_panel.ax().collections) == len(POSITIONS) + 1
    assert len(mpl3d_panel.ax().lines) == len(POSITIONS) + 1


def test_ridgeline_wall_points_add_scatter(mpl3d_panel: MatplotlibPanel) -> None:
    RidgelinePlot(
        POSITIONS,
        YGRID,
        ZMATRIX,
        wall=(POSITIONS, [0.1, 0.3, 0.2]),
        wall_points=(POSITIONS, [0.1, 0.3, 0.2]),
    ).render_matplotlib(mpl3d_panel)
    # ridge areas + wall area + wall-point scatter.
    assert len(mpl3d_panel.ax().collections) == len(POSITIONS) + 2


def test_ridgeline_plotly_trace_count(plotly_panel: PlotlyPanel) -> None:
    RidgelinePlot(POSITIONS, YGRID, ZMATRIX, line=(POSITIONS, [0.0, 0.1, 0.0])).render_plotly(
        plotly_panel
    )
    # mesh + outline per ridge, plus the ground line.
    assert len(plotly_panel.fig().data) == 2 * len(POSITIONS) + 1


def test_ridgeline_wrong_z_rows_raises() -> None:
    with pytest.raises(ValueError):
        RidgelinePlot(POSITIONS, YGRID, ZMATRIX[:2])


def test_ridgeline_wrong_z_columns_raises() -> None:
    with pytest.raises(ValueError):
        RidgelinePlot(POSITIONS, YGRID, [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
