"""Unit tests for the canvas wrappers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import pytest  # noqa: E402

from fgx.visualizing.elementing import MatplotlibCanvas, PlotlyCanvas  # noqa: E402

# ---------------------------------------------------------------------------
# MatplotlibCanvas
# ---------------------------------------------------------------------------


def test_matplotlib_canvas_accessor_returns_wrapped_axes() -> None:
    fig, ax = plt.subplots()
    try:
        assert MatplotlibCanvas(ax).ax() is ax
    finally:
        plt.close(fig)


def test_matplotlib_canvas_save_writes_file(tmp_path: Path) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    try:
        path = tmp_path / "out.png"
        MatplotlibCanvas(ax).save(str(path))
        assert path.exists() and path.stat().st_size > 0
    finally:
        plt.close(fig)


def test_matplotlib_canvas_show_delegates_to_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    fig, ax = plt.subplots()
    called: list[bool] = []
    try:
        monkeypatch.setattr(fig, "show", lambda *a, **k: called.append(True))
        MatplotlibCanvas(ax).show()
        assert called == [True]
    finally:
        plt.close(fig)


def test_matplotlib_canvas_save_invalid_path_raises() -> None:
    fig, ax = plt.subplots()
    try:
        with pytest.raises(FileNotFoundError):
            MatplotlibCanvas(ax).save("/nonexistent_dir_xyz/out.png")
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# PlotlyCanvas
# ---------------------------------------------------------------------------


def test_plotly_canvas_accessor_returns_wrapped_figure() -> None:
    fig = go.Figure()
    assert PlotlyCanvas(fig).fig() is fig


def test_plotly_canvas_save_writes_file(tmp_path: Path) -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1, 2], y=[2, 1]))
    path = tmp_path / "out.png"
    PlotlyCanvas(fig).save(str(path))
    assert path.exists() and path.stat().st_size > 0


def test_plotly_canvas_show_delegates_to_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    fig = go.Figure()
    called: list[bool] = []
    monkeypatch.setattr(fig, "show", lambda *a, **k: called.append(True))
    PlotlyCanvas(fig).show()
    assert called == [True]


def test_plotly_canvas_save_invalid_format_raises() -> None:
    fig = go.Figure()
    with pytest.raises(ValueError):
        PlotlyCanvas(fig).save("/tmp/out.unknownext")
