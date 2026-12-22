"""Unit tests for the panel wrappers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from fgx.visualizing.elementing import MatplotlibPanel, Panel, PlotlyPanel  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def drawn_mpl() -> Iterator[MatplotlibPanel]:
    """Provide a matplotlib panel with one line drawn, closing the figure afterwards."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    try:
        yield MatplotlibPanel(ax)
    finally:
        plt.close(fig)


@pytest.fixture
def drawn_plotly(go: ModuleType) -> PlotlyPanel:
    """Provide a plotly panel with one line trace."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1, 2], y=[2, 1]))
    return PlotlyPanel(fig)


# ---------------------------------------------------------------------------
# Panel (shared helpers)
# ---------------------------------------------------------------------------


def test_panel_normalize_format_lowercases_and_strips_dot() -> None:
    assert Panel._normalize_format(".PNG") == "png"


def test_panel_normalize_format_keeps_plain_name() -> None:
    assert Panel._normalize_format("svg") == "svg"


def test_panel_suffix_format_reads_suffix() -> None:
    assert Panel._suffix_format(Path("out/figure.HTML")) == "html"


def test_panel_suffix_format_without_suffix_is_empty() -> None:
    assert Panel._suffix_format("figure") == ""


# ---------------------------------------------------------------------------
# MatplotlibPanel
# ---------------------------------------------------------------------------


def test_matplotlib_panel_accessor_returns_wrapped_axes() -> None:
    fig, ax = plt.subplots()
    try:
        assert MatplotlibPanel(ax).ax() is ax
    finally:
        plt.close(fig)


def test_matplotlib_panel_figure_returns_parent_figure(drawn_mpl: MatplotlibPanel) -> None:
    assert drawn_mpl.figure() is drawn_mpl.ax().get_figure()


def test_matplotlib_panel_figure_walks_up_from_subfigure() -> None:
    fig = plt.figure()
    try:
        axes = fig.subfigures(1, 2)[0].add_subplot()
        assert MatplotlibPanel(axes).figure() is fig
    finally:
        plt.close(fig)


def test_matplotlib_panel_save_writes_file(drawn_mpl: MatplotlibPanel, tmp_path: Path) -> None:
    path = tmp_path / "out.png"
    drawn_mpl.save(str(path))
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_matplotlib_panel_save_accepts_path_and_infers_svg(
    drawn_mpl: MatplotlibPanel, tmp_path: Path
) -> None:
    path = tmp_path / "out.svg"
    drawn_mpl.save(path)
    assert b"<svg" in path.read_bytes()


def test_matplotlib_panel_save_writes_png_to_a_file_object(drawn_mpl: MatplotlibPanel) -> None:
    import io

    buffer = io.BytesIO()
    drawn_mpl.save(buffer)  # type: ignore[arg-type]
    assert buffer.getvalue()[:4] == b"\x89PNG"


def test_matplotlib_panel_save_invalid_path_raises(
    drawn_mpl: MatplotlibPanel, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        drawn_mpl.save(tmp_path / "missing_dir" / "out.png")


def test_matplotlib_panel_save_unknown_suffix_raises(
    drawn_mpl: MatplotlibPanel, tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        drawn_mpl.save(tmp_path / "out.unknownext")


def test_matplotlib_panel_to_bytes_png(drawn_mpl: MatplotlibPanel) -> None:
    assert drawn_mpl.to_bytes().startswith(PNG_MAGIC)


@pytest.mark.parametrize(
    ("name", "magic"),
    [("svg", b"<?xml"), ("PDF", b"%PDF"), ("jpg", b"\xff\xd8\xff"), (".png", PNG_MAGIC)],
)
def test_matplotlib_panel_to_bytes_formats(
    drawn_mpl: MatplotlibPanel, name: str, magic: bytes
) -> None:
    assert drawn_mpl.to_bytes(name).startswith(magic)


def test_matplotlib_panel_to_bytes_forwards_savefig_options(drawn_mpl: MatplotlibPanel) -> None:
    small = drawn_mpl.to_bytes("png", dpi=20)
    large = drawn_mpl.to_bytes("png", dpi=200)
    assert len(small) < len(large)


def test_matplotlib_panel_to_bytes_empty_figure_is_valid() -> None:
    fig, ax = plt.subplots()
    try:
        assert MatplotlibPanel(ax).to_bytes("png").startswith(PNG_MAGIC)
    finally:
        plt.close(fig)


def test_matplotlib_panel_to_bytes_unknown_format_raises(drawn_mpl: MatplotlibPanel) -> None:
    with pytest.raises(ValueError, match="Unsupported matplotlib export format"):
        drawn_mpl.to_bytes("html")


def _draw_figure() -> MatplotlibPanel:
    """Return a panel over a new pyplot figure with a line, an image, a hatch and a title."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.imshow([[0.0, 1.0], [1.0, 0.0]])
    ax.bar([0], [1], hatch="//")
    ax.set_title("same figure")
    return MatplotlibPanel(ax)


@pytest.mark.parametrize("name", ["png", "svg", "pdf"])
def test_matplotlib_panel_to_bytes_is_reproducible(name: str) -> None:
    first, second = _draw_figure(), _draw_figure()
    try:
        assert first.to_bytes(name) == second.to_bytes(name)
    finally:
        plt.close(first.figure())
        plt.close(second.figure())


@pytest.mark.parametrize("name", ["png", "svg", "pdf"])
def test_matplotlib_panel_save_is_reproducible(name: str, tmp_path: Path) -> None:
    first, second = _draw_figure(), _draw_figure()
    try:
        first.save(tmp_path / f"first.{name}")
        second.save(tmp_path / f"second.{name}")
        assert (tmp_path / f"first.{name}").read_bytes() == (
            tmp_path / f"second.{name}"
        ).read_bytes()
    finally:
        plt.close(first.figure())
        plt.close(second.figure())


def test_matplotlib_panel_exports_carry_no_creation_date(drawn_mpl: MatplotlibPanel) -> None:
    assert b"<dc:date>" not in drawn_mpl.to_bytes("svg")
    assert b"/CreationDate" not in drawn_mpl.to_bytes("pdf")


def test_matplotlib_panel_to_bytes_merges_user_metadata(drawn_mpl: MatplotlibPanel) -> None:
    page = drawn_mpl.to_bytes("svg", metadata={"Title": "fgx figure"})
    assert b"fgx figure" in page and b"<dc:date>" not in page


def test_matplotlib_panel_export_restores_the_svg_hash_salt_edge_case(
    drawn_mpl: MatplotlibPanel,
) -> None:
    before = matplotlib.rcParams["svg.hashsalt"]
    drawn_mpl.to_bytes("svg")
    assert matplotlib.rcParams["svg.hashsalt"] == before


def test_matplotlib_panel_show_uses_pyplot_for_pyplot_figures(
    drawn_mpl: MatplotlibPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append("pyplot"))
    monkeypatch.setattr(drawn_mpl.figure(), "show", lambda *a, **k: calls.append("figure"))
    drawn_mpl.show()
    assert calls == ["pyplot"]


def test_matplotlib_panel_show_from_subfigure_uses_pyplot(monkeypatch: pytest.MonkeyPatch) -> None:
    fig = plt.figure()
    calls: list[str] = []
    try:
        monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append("pyplot"))
        MatplotlibPanel(fig.subfigures(1, 2)[0].add_subplot()).show()
        assert calls == ["pyplot"]
    finally:
        plt.close(fig)


def test_matplotlib_panel_show_closed_figure_falls_back_to_figure_edge_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fig, ax = plt.subplots()
    plt.close(fig)
    calls: list[str] = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append("pyplot"))
    monkeypatch.setattr(fig, "show", lambda *a, **k: calls.append("figure"))
    MatplotlibPanel(ax).show()
    assert calls == ["figure"]


def test_matplotlib_panel_show_figure_outside_pyplot_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from matplotlib.figure import Figure

    calls: list[str] = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append("pyplot"))
    with pytest.raises(AttributeError, match="pyplot"):
        MatplotlibPanel(Figure().add_subplot()).show()
    assert calls == []


# ---------------------------------------------------------------------------
# PlotlyPanel
# ---------------------------------------------------------------------------


def test_plotly_panel_accessor_returns_wrapped_figure(go: ModuleType) -> None:
    fig = go.Figure()
    assert PlotlyPanel(fig).fig() is fig


def test_plotly_panel_to_bytes_html_is_standalone_page(drawn_plotly: PlotlyPanel) -> None:
    page = drawn_plotly.to_bytes("html").decode("utf-8")
    assert "<html>" in page and "plotly" in page.lower()


def test_plotly_panel_to_bytes_json_round_trips(drawn_plotly: PlotlyPanel) -> None:
    spec = json.loads(drawn_plotly.to_bytes("JSON"))
    assert spec["data"][0]["type"] == "scatter"


def test_plotly_panel_to_bytes_html_forwards_options(drawn_plotly: PlotlyPanel) -> None:
    full = drawn_plotly.to_bytes("html")
    lean = drawn_plotly.to_bytes("html", include_plotlyjs=False, full_html=False)
    assert len(lean) < len(full)


def _plotly_line(go: ModuleType, y: list[float]) -> PlotlyPanel:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1, 2], y=y))
    return PlotlyPanel(fig)


@pytest.mark.parametrize("name", ["html", "json"])
def test_plotly_panel_to_bytes_is_reproducible(go: ModuleType, name: str) -> None:
    assert _plotly_line(go, [2, 1]).to_bytes(name) == _plotly_line(go, [2, 1]).to_bytes(name)


def test_plotly_panel_save_html_is_reproducible(go: ModuleType, tmp_path: Path) -> None:
    _plotly_line(go, [2, 1]).save(tmp_path / "first.html")
    _plotly_line(go, [2, 1]).save(tmp_path / "second.html")
    assert (tmp_path / "first.html").read_bytes() == (tmp_path / "second.html").read_bytes()


def test_plotly_panel_html_div_ids_differ_between_figures_edge_case(go: ModuleType) -> None:
    first = _plotly_line(go, [2, 1])._html_div_id()
    second = _plotly_line(go, [1, 2])._html_div_id()
    assert first.startswith("fgx-") and first != second


def test_plotly_panel_to_bytes_html_keeps_a_given_div_id(drawn_plotly: PlotlyPanel) -> None:
    page = drawn_plotly.to_bytes("html", div_id="my-figure").decode("utf-8")
    assert 'id="my-figure"' in page


def test_plotly_panel_to_bytes_unknown_format_raises(drawn_plotly: PlotlyPanel) -> None:
    with pytest.raises(ValueError, match="Unsupported plotly export format"):
        drawn_plotly.to_bytes("bmp")


def test_plotly_panel_to_bytes_image_without_kaleido_raises(
    drawn_plotly: PlotlyPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "kaleido", None)
    with pytest.raises(ImportError, match=r"fgx\[plotly\]"):
        drawn_plotly.to_bytes("png")


def test_plotly_panel_to_bytes_png(drawn_plotly: PlotlyPanel, static_export: None) -> None:
    assert drawn_plotly.to_bytes("png", width=200, height=150).startswith(PNG_MAGIC)


def test_plotly_panel_to_bytes_svg(drawn_plotly: PlotlyPanel, static_export: None) -> None:
    assert b"<svg" in drawn_plotly.to_bytes("svg", width=200, height=150)


def test_plotly_panel_save_html(drawn_plotly: PlotlyPanel, tmp_path: Path) -> None:
    path = tmp_path / "out.html"
    drawn_plotly.save(path)
    assert b"<html>" in path.read_bytes()


def test_plotly_panel_save_json(drawn_plotly: PlotlyPanel, tmp_path: Path) -> None:
    path = tmp_path / "out.json"
    drawn_plotly.save(str(path))
    assert json.loads(path.read_bytes())["data"][0]["type"] == "scatter"


def test_plotly_panel_save_writes_png(
    drawn_plotly: PlotlyPanel, tmp_path: Path, static_export: None
) -> None:
    path = tmp_path / "out.png"
    drawn_plotly.save(str(path))
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plotly_panel_save_without_suffix_raises(drawn_plotly: PlotlyPanel, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="suffix"):
        drawn_plotly.save(tmp_path / "figure")


def test_plotly_panel_save_invalid_format_raises(drawn_plotly: PlotlyPanel, tmp_path: Path) -> None:
    path = tmp_path / "out.unknownext"
    with pytest.raises(ValueError):
        drawn_plotly.save(str(path))
    assert not path.exists()


def test_plotly_panel_save_invalid_path_raises(drawn_plotly: PlotlyPanel, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        drawn_plotly.save(tmp_path / "missing_dir" / "out.html")


def test_plotly_panel_show_delegates_to_figure(
    go: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig = go.Figure()
    called: list[bool] = []
    monkeypatch.setattr(fig, "show", lambda *a, **k: called.append(True))
    PlotlyPanel(fig).show()
    assert called == [True]


# ---------------------------------------------------------------------------
# Drawing and axis operations
# ---------------------------------------------------------------------------


def test_matplotlib_panel_draw_uses_the_matplotlib_render(mpl_panel: MatplotlibPanel) -> None:
    from fgx.visualizing.elementing import Line

    mpl_panel.draw(Line([0.0, 1.0], [1.0, 0.0]))
    assert len(mpl_panel.ax().lines) == 1


def test_plotly_panel_draw_uses_the_plotly_render(plotly_panel: PlotlyPanel) -> None:
    from fgx.visualizing.elementing import Line

    plotly_panel.draw(Line([0.0, 1.0], [1.0, 0.0]), {"linewidth": 3.0})
    assert plotly_panel.fig().data[0].line.width == 3.0


def test_panel_draw_unknown_style_raises(mpl_panel: MatplotlibPanel) -> None:
    from fgx.visualizing.elementing import Line

    with pytest.raises(KeyError):
        mpl_panel.draw(Line([0.0, 1.0], [1.0, 0.0]), {"no_such_style": 1})


def test_panels_set_x_ticks(mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel) -> None:
    ticks = {0.0: "a", 1.0: "b"}
    mpl_panel.set_x_ticks(ticks)
    plotly_panel.set_x_ticks(ticks)
    assert [label.get_text() for label in mpl_panel.ax().get_xticklabels()] == ["a", "b"]
    assert list(plotly_panel.fig().layout.xaxis.ticktext) == ["a", "b"]


def test_panels_set_x_limits(mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel) -> None:
    mpl_panel.set_x_limits(-1.0, 2.0)
    plotly_panel.set_x_limits(-1.0, 2.0)
    assert mpl_panel.ax().get_xlim() == (-1.0, 2.0)
    assert list(plotly_panel.fig().layout.xaxis.range) == [-1.0, 2.0]


def test_panels_hide_ticks(mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel) -> None:
    mpl_panel.hide_ticks()
    plotly_panel.hide_ticks()
    assert len(mpl_panel.ax().get_xticks()) == 0
    assert len(mpl_panel.ax().get_yticks()) == 0
    assert plotly_panel.fig().layout.xaxis.showticklabels is False
    assert plotly_panel.fig().layout.yaxis.showticklabels is False


def test_panels_hide_y_ticks(mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel) -> None:
    mpl_panel.hide_y_ticks()
    plotly_panel.hide_y_ticks()
    assert len(mpl_panel.ax().get_yticks()) == 0
    assert plotly_panel.fig().layout.yaxis.showticklabels is False


def test_matplotlib_panel_headroom_reads_the_drawn_maximum(drawn_mpl: MatplotlibPanel) -> None:
    drawn_mpl.add_headroom(0.5, data_max=100.0)
    assert drawn_mpl.ax().get_ylim() == (0.0, 2.0)


def test_plotly_panel_headroom_uses_the_given_maximum(plotly_panel: PlotlyPanel) -> None:
    plotly_panel.add_headroom(0.2, data_max=4.0)
    assert list(plotly_panel.fig().layout.yaxis.range) == [0.0, 5.0]


def test_panel_headroom_outside_zero_one_changes_nothing_edge_case(
    drawn_mpl: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    before = drawn_mpl.ax().get_ylim()
    drawn_mpl.add_headroom(1.0, data_max=1.0)
    plotly_panel.add_headroom(0.0, data_max=1.0)
    assert drawn_mpl.ax().get_ylim() == before
    assert plotly_panel.fig().layout.yaxis.range is None


def test_matplotlib_panel_color_legend(mpl_panel: MatplotlibPanel) -> None:
    from fgx.visualizing import Color

    mpl_panel.add_color_legend(["a", "b"], [Color.from_name("red"), Color.from_name("blue")])
    legend = mpl_panel.ax().get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["a", "b"]


def test_plotly_panel_color_legend_adds_nothing(plotly_panel: PlotlyPanel) -> None:
    from fgx.visualizing import Color

    plotly_panel.add_color_legend(["a"], [Color.from_name("red")])
    assert len(plotly_panel.fig().data) == 0


def test_panel_color_legend_needs_one_color_per_label(mpl_panel: MatplotlibPanel) -> None:
    from fgx.visualizing import Color

    with pytest.raises(ValueError):
        mpl_panel.add_color_legend(["a", "b"], [Color.from_name("red")])


def test_panels_close(plotly_panel: PlotlyPanel) -> None:
    fig, ax = plt.subplots()
    assert MatplotlibPanel(ax).close() is True
    assert not plt.fignum_exists(fig.number)
    assert plotly_panel.close() is False
