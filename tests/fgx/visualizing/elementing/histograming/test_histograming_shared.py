"""Unit tests for the package-private histogram helpers."""

from __future__ import annotations

from fgx.visualizing.elementing.histograming._shared import plotly_bar_marker


def test_plotly_bar_marker_adds_edge_width() -> None:
    marker = plotly_bar_marker({"color": "red", "line": {"color": "grey"}})
    assert marker == {"color": "red", "line": {"color": "grey", "width": 1.0}}


def test_plotly_bar_marker_does_not_modify_input() -> None:
    original = {"line": {"color": "grey"}}
    plotly_bar_marker(original)
    assert original == {"line": {"color": "grey"}}


def test_plotly_bar_marker_keeps_explicit_width() -> None:
    marker = plotly_bar_marker({"line": {"color": "grey", "width": 3.0}})
    assert marker["line"]["width"] == 3.0


def test_plotly_bar_marker_without_line_is_unchanged() -> None:
    assert plotly_bar_marker({"color": "red"}) == {"color": "red"}
