"""Shared fixtures for visualizing tests (plotting, composing)."""

from __future__ import annotations

from collections.abc import Iterator
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from fgx.visualizing import Color, MatplotlibCanvas, PlotlyCanvas  # noqa: E402


@pytest.fixture
def go() -> ModuleType:
    """Provide ``plotly.graph_objects``, skipping the test when plotly is missing."""
    return pytest.importorskip("plotly.graph_objects")


@pytest.fixture
def mpl_canvas() -> Iterator[MatplotlibCanvas]:
    fig, ax = plt.subplots()
    try:
        yield MatplotlibCanvas(ax)
    finally:
        plt.close(fig)


@pytest.fixture
def plotly_canvas(go: ModuleType) -> PlotlyCanvas:
    return PlotlyCanvas(go.Figure())


@pytest.fixture(scope="session")
def static_export() -> None:
    """Skip the test unless plotly can write static images (kaleido and a browser)."""
    graph_objects = pytest.importorskip("plotly.graph_objects")
    pytest.importorskip("kaleido")
    try:
        graph_objects.Figure().to_image(format="png", width=10, height=10)
    except Exception as error:  # kaleido needs a local Chrome/Chromium
        pytest.skip(f"plotly static image export is unavailable: {error}")


@pytest.fixture
def red() -> Color:
    return Color.from_name("red")


@pytest.fixture
def blue() -> Color:
    return Color.from_name("blue")
