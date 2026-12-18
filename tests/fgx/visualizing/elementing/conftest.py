"""Shared fixtures for elementing tests."""

from __future__ import annotations

from collections.abc import Iterator
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from fgx.visualizing.coloring import Color  # noqa: E402
from fgx.visualizing.elementing import MatplotlibCanvas, PlotlyCanvas  # noqa: E402


@pytest.fixture
def mpl_canvas() -> Iterator[MatplotlibCanvas]:
    """Provide a fresh matplotlib canvas and close its figure afterwards."""
    fig, ax = plt.subplots()
    try:
        yield MatplotlibCanvas(ax)
    finally:
        plt.close(fig)


@pytest.fixture
def plotly_canvas(go: ModuleType) -> PlotlyCanvas:
    """Provide a fresh plotly canvas wrapping an empty figure (skipped without plotly)."""
    return PlotlyCanvas(go.Figure())


@pytest.fixture
def red() -> Color:
    """Provide an opaque red color."""
    return Color.from_name("red")


@pytest.fixture
def blue() -> Color:
    """Provide an opaque blue color."""
    return Color.from_name("blue")
