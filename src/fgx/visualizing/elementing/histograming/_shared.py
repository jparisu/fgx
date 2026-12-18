"""Package-private helpers shared by the histogram elements."""

from __future__ import annotations

from typing import Any

_EDGE_WIDTH = 1.0
"""Bar edge width (points) on plotly, matching matplotlib's default patch line width."""


def plotly_bar_marker(marker: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a plotly bar ``marker`` whose edge line has a visible width.

    Plotly bars draw no edge unless the line has a width; matplotlib draws a
    1-point edge whenever an edge color is set. A marker with an edge ``line``
    but no ``width`` gets that 1-point width.

    Args:
        marker: A plotly ``marker`` dict, possibly with a ``line`` entry.

    Returns:
        A new marker dict (the input is not modified).
    """
    result = dict(marker)
    line = result.get("line")
    if isinstance(line, dict) and "width" not in line:
        result["line"] = {**line, "width": _EDGE_WIDTH}
    return result
