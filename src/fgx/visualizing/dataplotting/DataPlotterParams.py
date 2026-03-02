"""Typed plotting parameter definitions shared by plotter primitives."""

from __future__ import annotations

from abc import ABC
from typing import Any

from fgx.utilizing.structuring.GenericEnumRegistry import GenericEnumRegistry
from fgx.utilizing.structuring.GenericParameter import GenericParameter


class DataPlotterParams(GenericParameter, ABC):
    """Base dataclass mixin for plotting parameter objects."""

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Return accepted input aliases for shared plotting keys.

        Returns:
            Mapping from alternate external keys to canonical dataclass fields.
        """
        return {
            "opacity": "alpha",
        }


class ScatterSymbol(GenericEnumRegistry):
    """Backend-compatible marker symbols for scatter-like points."""

    CIRCLE = ("circle", "o")
    SQUARE = ("square", "s")
    DIAMOND = ("diamond", "D")
    X = ("x", "x")
    CROSS = ("cross", "+")
    HEXAGON = ("hexagon", "h")
    HEXAGON2 = ("hexagon2", "H")
    TRIANGLE_UP = ("triangle-up", "^")
    TRIANGLE_DOWN = ("triangle-down", "v")
    TRIANGLE_LEFT = ("triangle-left", "<")
    TRIANGLE_RIGHT = ("triangle-right", ">")
    POINT = ("point", ".")
    PIXEL = ("pixel", ",")
    STAR = ("star", "*")
    PENTAGON = ("pentagon", "p")
    LINE_NS = ("line-ns", "|")

    def to_plotly(self) -> str:
        """Return the Plotly marker symbol."""
        mapping = {
            # Plotly does not provide direct "point"/"pixel" symbols.
            "point": "circle",
            "pixel": "square",
        }
        return mapping.get(self.get(0), self.get(0))

    def to_matplotlib(self) -> str:
        """Return the Matplotlib marker symbol."""
        return self.get(1)

    @classmethod
    def convert_to_scattersymbol(cls, target: str, throw: bool = True) -> ScatterSymbol | None:
        """Resolve a string into a ``ScatterSymbol`` member.

        Args:
            target: Candidate enum key/value.
            throw: If ``True``, raise when resolution fails.

        Returns:
            Matching enum member or the enum default.
        """
        return cls.find(target, throw=throw)

    @classmethod
    def default(cls) -> Any:
        """Return the default marker symbol."""
        return cls.CIRCLE


class LineStyle(GenericEnumRegistry):
    """Backend-compatible line style definitions."""

    SOLID = ("solid", "-")
    DASHED = ("dashed", "--")
    DASHDOT = ("dashdot", "-.")
    DOTTED = ("dotted", ":")

    def to_plotly(self) -> str:
        """Return the Plotly line dash style."""
        mapping = {
            "dashed": "dash",
            "dotted": "dot",
        }
        return mapping.get(self.get(0), self.get(0))

    def to_matplotlib(self) -> str:
        """Return the Matplotlib line style."""
        return self.get(1)

    @classmethod
    def convert_to_linestyle(cls, target: str, throw: bool = True) -> LineStyle | None:
        """Resolve a string into a ``LineStyle`` member.

        Args:
            target: Candidate enum key/value.
            throw: If ``True``, raise when resolution fails.

        Returns:
            Matching enum member or the enum default.
        """
        return cls.find(target, throw=throw)

    @classmethod
    def default(cls) -> Any:
        """Return the default line style."""
        return cls.SOLID


class Color(GenericEnumRegistry):
    """Named backend-compatible colors."""

    BLUE = "blue"
    RED = "red"
    GREEN = "green"
    ORANGE = "orange"
    PURPLE = "purple"
    CYAN = "cyan"
    MAGENTA = "magenta"
    YELLOW = "yellow"
    BLACK = "black"
    GRAY = "gray"
    PINK = "pink"
    BROWN = "brown"

    def to_plotly(self) -> str:
        """Return the Plotly color token."""
        return self.value

    def to_matplotlib(self) -> str:
        """Return the Matplotlib color token."""
        return self.value

    @classmethod
    def convert_to_color(cls, target: str, throw: bool = True) -> Color | None:
        """Resolve a string into a ``Color`` member.

        Args:
            target: Candidate enum key/value.
            throw: If ``True``, raise when resolution fails.

        Returns:
            Matching enum member or the enum default.
        """
        return cls.find(target, throw=throw)

    @classmethod
    def default(cls) -> Any:
        """Return the default color."""
        return cls.BLUE
