"""Shared fixtures for visualizing tests (plotting, composing)."""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import pytest  # noqa: E402

from fgx.visualizing import Color, MatplotlibCanvas, PlotlyCanvas  # noqa: E402


@pytest.fixture
def mpl_canvas() -> Iterator[MatplotlibCanvas]:
    fig, ax = plt.subplots()
    try:
        yield MatplotlibCanvas(ax)
    finally:
        plt.close(fig)


@pytest.fixture
def plotly_canvas() -> PlotlyCanvas:
    return PlotlyCanvas(go.Figure())


@pytest.fixture
def red() -> Color:
    return Color.from_name("red")


@pytest.fixture
def blue() -> Color:
    return Color.from_name("blue")
