"""Integration tests: Canvas + DataPlotter render round-trips in both backends."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fgx.visualizing import (  # noqa: E402
    Area,
    AreaBetweenCurve,
    AreaUnderCurve,
    BandPlot,
    BoxPlot,
    Collection,
    Color,
    Empty,
    ErrorBar,
    FilledLinePlot,
    Histogram,
    Line,
    LineBundle,
    LineCloudPlot,
    LineParameter,
    LinePlot,
    MatplotlibCanvas,
    PlotlyCanvas,
    Point,
    PointParameter,
    Scatter,
    SegmentedLine,
    StackedArea,
    StackedHistogram,
    ViolinPlot,
    WeightedLinePlot,
    WeightedOpacityLine,
    WeightedWidthLine,
)

go = pytest.importorskip("plotly.graph_objects")

RED = Color.from_name("red")
BLUE = Color.from_name("blue")
NAN = float("nan")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _static_export_available() -> bool:
    """Return whether plotly can write static images here (kaleido and a browser)."""
    try:
        go.Figure().to_image(format="png", width=10, height=10)
    except Exception:  # kaleido missing, or no Chrome/Chromium for kaleido
        return False
    return True


def _one_of_each() -> list:
    """Return one representative element from every elementing submodule."""
    return [
        Point(0.0, 0.0, PointParameter(color=RED, marker="o", size=6.0)),  # pointing
        Scatter([1, 2, 3], [1, 2, 3]),  # pointing
        ErrorBar([1, 2], [1, 2], xerr=0.1, yerr=[0.1, 0.2]),  # pointing
        Line([0, 1, 2], [0, 1, 0]),  # lining
        LineBundle([([0, 1, 2], [0, 1, 0]), ([0, 1], [1, 0])]),  # lining
        WeightedWidthLine([0, 1, 2], [0, 1, 0], [1.0, 3.0]),  # lining
        WeightedOpacityLine([0, 1, 2], [0, 1, 0], [0.3, 0.8]),  # lining
        Area([0, 1, 2], [1, 2, 1], [0, 0, 0]),  # spanning
        StackedArea([0, 1, 2], [[1, 1, 1], [1, 2, 1]]),  # spanning
        Histogram([1, 2, 2, 3], bins=3),  # histograming
        StackedHistogram([[1, 2], [2, 3]], bins=2),  # histograming
        BoxPlot([1, 2, 3, 4, 5], "box"),  # boxing
        ViolinPlot([1, 2, 3, 4, 5], "violin"),  # boxing
        Empty(),  # grouping
    ]


def test_all_elements_render_matplotlib_round_trip(tmp_path: Path) -> None:
    fig, ax = plt.subplots()
    canvas = MatplotlibCanvas(ax)
    try:
        collection = Collection(_one_of_each())
        collection.render_matplotlib(canvas)
        path = tmp_path / "elements.png"
        canvas.save(str(path))
        assert path.exists() and path.stat().st_size > 0
    finally:
        plt.close(fig)


def test_all_elements_render_plotly_round_trip() -> None:
    canvas = PlotlyCanvas(go.Figure())
    Collection(_one_of_each()).render_plotly(canvas)
    # Every non-empty element contributes at least one trace.
    assert len(canvas.fig().data) >= 12


def test_plotly_save_round_trip(tmp_path: Path) -> None:
    if not _static_export_available():
        pytest.skip("plotly static image export (kaleido + browser) is unavailable")
    canvas = PlotlyCanvas(go.Figure())
    Line([0, 1, 2], [0, 1, 0], None).render_plotly(canvas)
    path = tmp_path / "line.png"
    canvas.save(str(path))
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plotly_html_round_trip_without_kaleido(tmp_path: Path) -> None:
    canvas = PlotlyCanvas(go.Figure())
    Collection(_one_of_each()).render_plotly(canvas)
    path = tmp_path / "elements.html"
    canvas.save(path)
    assert b"<html>" in path.read_bytes()


def test_matplotlib_to_bytes_round_trip() -> None:
    fig, ax = plt.subplots()
    try:
        canvas = MatplotlibCanvas(ax)
        Collection(_one_of_each()).render_matplotlib(canvas)
        assert canvas.to_bytes("png").startswith(PNG_MAGIC)
        assert b"<svg" in canvas.to_bytes("svg")
    finally:
        plt.close(fig)


def _nan_elements() -> list:
    """Return every line/area/band element fed a NaN in y (or in its weights)."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [0.0, 1.0, NAN, 1.0, 0.0]
    return [
        Line(x, y),
        SegmentedLine([(x, y)]),
        LineBundle([(x, y)], widths=[[1.0, NAN, 2.0, 2.0]]),
        WeightedWidthLine(x, y, [1.0, 2.0, NAN, 3.0]),
        WeightedOpacityLine(x, y, [0.2, NAN, 0.5, 0.9]),
        Area(x, y, [0.0] * 5),
        AreaBetweenCurve(x, y, [-1.0, -1.0, -1.0, NAN, -1.0]),
        AreaUnderCurve(x, y),
        StackedArea(x, [y, [1.0, NAN, 1.0, 1.0, 1.0]]),
        LinePlot(x, y),
        FilledLinePlot(x, y),
        BandPlot(x, [v - 1.0 for v in y], [v + 1.0 for v in y], center=y),
        WeightedLinePlot(x, y, [1.0, NAN, 1.0, 2.0, 3.0], mode="width"),
        WeightedLinePlot(x, y, [0.1, 0.2, 0.3, NAN, 0.5], mode="opacity"),
        LineCloudPlot([y, x], x=x, widths=[[1.0] * 5, [1.0, 2.0, NAN, 2.0, 1.0]]),
    ]


def test_nan_is_a_gap_never_a_crash_on_matplotlib() -> None:
    fig, ax = plt.subplots()
    try:
        canvas = MatplotlibCanvas(ax)
        for element in _nan_elements():
            element.render_matplotlib(canvas)
        assert canvas.to_bytes("png").startswith(PNG_MAGIC)
        assert np.all(np.isfinite(ax.dataLim.get_points()))
    finally:
        plt.close(fig)


def test_nan_is_a_gap_never_a_crash_on_plotly() -> None:
    canvas = PlotlyCanvas(go.Figure())
    for element in _nan_elements():
        element.render_plotly(canvas)
    # Nothing connects across a gap: every trace keeps gaps open.
    assert all(trace.connectgaps in (None, False) for trace in canvas.fig().data)
    assert b'"data"' in canvas.to_bytes("json")


def test_line_bundle_is_one_matplotlib_collection() -> None:
    fig, ax = plt.subplots()
    try:
        polylines = [([0, 1, 2], [0, 1, 0]) for _ in range(20)]
        LineBundle(polylines, LineParameter(color=RED, alpha=0.3)).render_matplotlib(
            MatplotlibCanvas(ax)
        )
        assert len(ax.collections) == 1
        assert len(ax.lines) == 0
    finally:
        plt.close(fig)


def test_line_bundle_is_one_plotly_trace() -> None:
    canvas = PlotlyCanvas(go.Figure())
    polylines = [([0, 1, 2], [0, 1, 0]) for _ in range(20)]
    LineBundle(polylines, LineParameter(color=RED, alpha=0.3)).render_plotly(canvas)
    assert len(canvas.fig().data) == 1


def test_line_bundle_drops_degenerate_polylines() -> None:
    fig, ax = plt.subplots()
    try:
        # A single-vertex polyline cannot form a segment and is dropped, leaving
        # nothing to draw.
        LineBundle([([0.0], [0.0])]).render_matplotlib(MatplotlibCanvas(ax))
        assert len(ax.collections) == 0
    finally:
        plt.close(fig)


def test_line_bundle_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        LineBundle([([0, 1, 2], [0, 1])])


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_dict_params_override_at_render(backend: str) -> None:
    point = Point(1.0, 1.0)
    if backend == "matplotlib":
        fig, ax = plt.subplots()
        try:
            point.render_matplotlib(MatplotlibCanvas(ax), {"color": BLUE, "marker": "s"})
            assert len(ax.lines) == 1
        finally:
            plt.close(fig)
    else:
        canvas = PlotlyCanvas(go.Figure())
        point.render_plotly(canvas, {"color": BLUE, "size": 4.0})
        assert canvas.fig().data[0].marker.color.startswith("rgba(")
