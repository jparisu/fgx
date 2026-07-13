"""Unit tests for DataPlotter effective-params resolution."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import DataPlotter, DataPlotterParameter


class StubParameter(DataPlotterParameter):
    def __init__(self, color: Color | None = None, size: float | None = None) -> None:
        self.color = color
        self.size = size

    @classmethod
    def attributes(cls) -> dict[str, type]:
        return {"color": Color, "size": float}


class StubPlotter(DataPlotter):
    _param_class = StubParameter

    def render_matplotlib(self, canvas: Any, params: Any = None) -> None:  # pragma: no cover
        pass

    def render_plotly(self, canvas: Any, params: Any = None) -> None:  # pragma: no cover
        pass


RED = Color.from_name("red")
BLUE = Color.from_name("blue")


def test_effective_params_neither_returns_all_none() -> None:
    effective = StubPlotter()._effective_params(None)
    assert isinstance(effective, StubParameter)
    assert effective.color is None and effective.size is None


def test_effective_params_self_only() -> None:
    stored = StubParameter(color=RED)
    effective = StubPlotter(stored)._effective_params(None)
    assert effective is stored


def test_effective_params_call_site_only() -> None:
    call_site = StubParameter(color=BLUE)
    effective = StubPlotter()._effective_params(call_site)
    assert effective is call_site


def test_effective_params_both_call_site_priority_with_fallback() -> None:
    stored = StubParameter(color=RED, size=1.0)
    call_site = StubParameter(color=BLUE)
    effective = StubPlotter(stored)._effective_params(call_site)
    assert effective.color == BLUE  # call-site wins
    assert effective.size == 1.0  # fallback to stored


def test_effective_params_dict_is_converted() -> None:
    effective = StubPlotter()._effective_params({"color": RED})
    assert isinstance(effective, StubParameter)
    assert effective.color == RED


def test_effective_params_dict_merges_with_stored() -> None:
    stored = StubParameter(size=2.0)
    effective = StubPlotter(stored)._effective_params({"color": RED})
    assert effective.color == RED
    assert effective.size == 2.0
