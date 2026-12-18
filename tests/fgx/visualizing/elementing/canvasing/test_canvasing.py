"""Unit tests for the canvas wrappers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from fgx.visualizing.elementing import Canvas, MatplotlibCanvas, PlotlyCanvas  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def drawn_mpl() -> Iterator[MatplotlibCanvas]:
    """Provide a matplotlib canvas with one line drawn, closing the figure afterwards."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    try:
        yield MatplotlibCanvas(ax)
    finally:
        plt.close(fig)


@pytest.fixture
def drawn_plotly(go: ModuleType) -> PlotlyCanvas:
    """Provide a plotly canvas with one line trace."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1, 2], y=[2, 1]))
    return PlotlyCanvas(fig)


# ---------------------------------------------------------------------------
# Canvas (shared helpers)
# ---------------------------------------------------------------------------


def test_canvas_normalize_format_lowercases_and_strips_dot() -> None:
    assert Canvas._normalize_format(".PNG") == "png"


def test_canvas_normalize_format_keeps_plain_name() -> None:
    assert Canvas._normalize_format("svg") == "svg"


def test_canvas_suffix_format_reads_suffix() -> None:
    assert Canvas._suffix_format(Path("out/figure.HTML")) == "html"


def test_canvas_suffix_format_without_suffix_is_empty() -> None:
    assert Canvas._suffix_format("figure") == ""


# ---------------------------------------------------------------------------
# MatplotlibCanvas
# ---------------------------------------------------------------------------


def test_matplotlib_canvas_accessor_returns_wrapped_axes() -> None:
    fig, ax = plt.subplots()
    try:
        assert MatplotlibCanvas(ax).ax() is ax
    finally:
        plt.close(fig)


def test_matplotlib_canvas_figure_returns_parent_figure(drawn_mpl: MatplotlibCanvas) -> None:
    assert drawn_mpl.figure() is drawn_mpl.ax().get_figure()


def test_matplotlib_canvas_figure_walks_up_from_subfigure() -> None:
    fig = plt.figure()
    try:
        axes = fig.subfigures(1, 2)[0].add_subplot()
        assert MatplotlibCanvas(axes).figure() is fig
    finally:
        plt.close(fig)


def test_matplotlib_canvas_save_writes_file(drawn_mpl: MatplotlibCanvas, tmp_path: Path) -> None:
    path = tmp_path / "out.png"
    drawn_mpl.save(str(path))
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_matplotlib_canvas_save_accepts_path_and_infers_svg(
    drawn_mpl: MatplotlibCanvas, tmp_path: Path
) -> None:
    path = tmp_path / "out.svg"
    drawn_mpl.save(path)
    assert b"<svg" in path.read_bytes()


def test_matplotlib_canvas_save_invalid_path_raises(
    drawn_mpl: MatplotlibCanvas, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        drawn_mpl.save(tmp_path / "missing_dir" / "out.png")


def test_matplotlib_canvas_save_unknown_suffix_raises(
    drawn_mpl: MatplotlibCanvas, tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        drawn_mpl.save(tmp_path / "out.unknownext")


def test_matplotlib_canvas_to_bytes_png(drawn_mpl: MatplotlibCanvas) -> None:
    assert drawn_mpl.to_bytes().startswith(PNG_MAGIC)


@pytest.mark.parametrize(
    ("name", "magic"),
    [("svg", b"<?xml"), ("PDF", b"%PDF"), ("jpg", b"\xff\xd8\xff"), (".png", PNG_MAGIC)],
)
def test_matplotlib_canvas_to_bytes_formats(
    drawn_mpl: MatplotlibCanvas, name: str, magic: bytes
) -> None:
    assert drawn_mpl.to_bytes(name).startswith(magic)


def test_matplotlib_canvas_to_bytes_forwards_savefig_options(drawn_mpl: MatplotlibCanvas) -> None:
    small = drawn_mpl.to_bytes("png", dpi=20)
    large = drawn_mpl.to_bytes("png", dpi=200)
    assert len(small) < len(large)


def test_matplotlib_canvas_to_bytes_empty_figure_is_valid() -> None:
    fig, ax = plt.subplots()
    try:
        assert MatplotlibCanvas(ax).to_bytes("png").startswith(PNG_MAGIC)
    finally:
        plt.close(fig)


def test_matplotlib_canvas_to_bytes_unknown_format_raises(drawn_mpl: MatplotlibCanvas) -> None:
    with pytest.raises(ValueError, match="Unsupported matplotlib export format"):
        drawn_mpl.to_bytes("html")


def test_matplotlib_canvas_show_delegates_to_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    fig, ax = plt.subplots()
    called: list[bool] = []
    try:
        monkeypatch.setattr(fig, "show", lambda *a, **k: called.append(True))
        MatplotlibCanvas(ax).show()
        assert called == [True]
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# PlotlyCanvas
# ---------------------------------------------------------------------------


def test_plotly_canvas_accessor_returns_wrapped_figure(go: ModuleType) -> None:
    fig = go.Figure()
    assert PlotlyCanvas(fig).fig() is fig


def test_plotly_canvas_to_bytes_html_is_standalone_page(drawn_plotly: PlotlyCanvas) -> None:
    page = drawn_plotly.to_bytes("html").decode("utf-8")
    assert "<html>" in page and "plotly" in page.lower()


def test_plotly_canvas_to_bytes_json_round_trips(drawn_plotly: PlotlyCanvas) -> None:
    spec = json.loads(drawn_plotly.to_bytes("JSON"))
    assert spec["data"][0]["type"] == "scatter"


def test_plotly_canvas_to_bytes_html_forwards_options(drawn_plotly: PlotlyCanvas) -> None:
    full = drawn_plotly.to_bytes("html")
    lean = drawn_plotly.to_bytes("html", include_plotlyjs=False, full_html=False)
    assert len(lean) < len(full)


def test_plotly_canvas_to_bytes_unknown_format_raises(drawn_plotly: PlotlyCanvas) -> None:
    with pytest.raises(ValueError, match="Unsupported plotly export format"):
        drawn_plotly.to_bytes("bmp")


def test_plotly_canvas_to_bytes_image_without_kaleido_raises(
    drawn_plotly: PlotlyCanvas, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "kaleido", None)
    with pytest.raises(ImportError, match=r"fgx\[plotly\]"):
        drawn_plotly.to_bytes("png")


def test_plotly_canvas_to_bytes_png(drawn_plotly: PlotlyCanvas, static_export: None) -> None:
    assert drawn_plotly.to_bytes("png", width=200, height=150).startswith(PNG_MAGIC)


def test_plotly_canvas_to_bytes_svg(drawn_plotly: PlotlyCanvas, static_export: None) -> None:
    assert b"<svg" in drawn_plotly.to_bytes("svg", width=200, height=150)


def test_plotly_canvas_save_html(drawn_plotly: PlotlyCanvas, tmp_path: Path) -> None:
    path = tmp_path / "out.html"
    drawn_plotly.save(path)
    assert b"<html>" in path.read_bytes()


def test_plotly_canvas_save_json(drawn_plotly: PlotlyCanvas, tmp_path: Path) -> None:
    path = tmp_path / "out.json"
    drawn_plotly.save(str(path))
    assert json.loads(path.read_bytes())["data"][0]["type"] == "scatter"


def test_plotly_canvas_save_writes_png(
    drawn_plotly: PlotlyCanvas, tmp_path: Path, static_export: None
) -> None:
    path = tmp_path / "out.png"
    drawn_plotly.save(str(path))
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plotly_canvas_save_without_suffix_raises(
    drawn_plotly: PlotlyCanvas, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="suffix"):
        drawn_plotly.save(tmp_path / "figure")


def test_plotly_canvas_save_invalid_format_raises(
    drawn_plotly: PlotlyCanvas, tmp_path: Path
) -> None:
    path = tmp_path / "out.unknownext"
    with pytest.raises(ValueError):
        drawn_plotly.save(str(path))
    assert not path.exists()


def test_plotly_canvas_save_invalid_path_raises(drawn_plotly: PlotlyCanvas, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        drawn_plotly.save(tmp_path / "missing_dir" / "out.html")


def test_plotly_canvas_show_delegates_to_figure(
    go: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig = go.Figure()
    called: list[bool] = []
    monkeypatch.setattr(fig, "show", lambda *a, **k: called.append(True))
    PlotlyCanvas(fig).show()
    assert called == [True]
