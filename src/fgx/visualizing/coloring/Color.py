"""Immutable RGBA color value object."""

from __future__ import annotations

import matplotlib.cm
import matplotlib.colors

from fgx.visualizing.coloring.ColorRegistry import ColorRegistry

_RGBA = tuple[float, float, float, float]


class Color:
    """Immutable color stored as a normalised RGBA tuple in [0, 1].

    Construct via the class-method factories. All manipulation methods return
    new :class:`Color` instances; the original is never modified.
    """

    __slots__ = ("_rgba",)

    def __init__(self, rgba: _RGBA) -> None:
        self._rgba: _RGBA = rgba

    # -----------------------------------------------------------------------
    # Constructors
    # -----------------------------------------------------------------------

    @classmethod
    def from_name(cls, name: str) -> Color:
        """Create from a named color string (e.g. ``'red'``, ``'blue'``).

        Custom names registered in :class:`ColorRegistry` take priority;
        unregistered names fall back to :func:`matplotlib.colors.to_rgba`.

        Args:
            name: Color name recognised by :class:`ColorRegistry` or matplotlib.

        Raises:
            ValueError: If *name* is not recognised by matplotlib.
        """
        registry = ColorRegistry()
        try:
            rgba = registry.get(name)
            return cls(tuple(rgba))  # type: ignore[arg-type]
        except KeyError:
            pass
        arr = matplotlib.colors.to_rgba(name)
        return cls((float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])))

    @classmethod
    def from_hex(cls, hex_str: str) -> Color:
        """Create from a hex string (``'#ff0000'`` or ``'#ff0000ff'``).

        Args:
            hex_str: Six- or eight-digit hex string with a leading ``#``.

        Raises:
            ValueError: If *hex_str* does not match the expected format.
        """
        stripped = hex_str.lstrip("#")
        if len(stripped) == 6:
            r = int(stripped[0:2], 16)
            g = int(stripped[2:4], 16)
            b = int(stripped[4:6], 16)
            return cls((r / 255.0, g / 255.0, b / 255.0, 1.0))
        if len(stripped) == 8:
            r = int(stripped[0:2], 16)
            g = int(stripped[2:4], 16)
            b = int(stripped[4:6], 16)
            a = int(stripped[6:8], 16)
            return cls((r / 255.0, g / 255.0, b / 255.0, a / 255.0))
        raise ValueError(f"Invalid hex color string: {hex_str!r}")

    @classmethod
    def from_rgb(cls, rgb: tuple[int, int, int]) -> Color:
        """Create from an RGB tuple of integers in [0, 255] with full opacity.

        Args:
            rgb: ``(R, G, B)`` integers in ``[0, 255]``.
        """
        r, g, b = rgb
        return cls((r / 255.0, g / 255.0, b / 255.0, 1.0))

    @classmethod
    def from_rgba(cls, rgba: tuple[int, int, int, int]) -> Color:
        """Create from an RGBA tuple of integers in [0, 255].

        Args:
            rgba: ``(R, G, B, A)`` integers in ``[0, 255]``.
        """
        r, g, b, a = rgba
        return cls((r / 255.0, g / 255.0, b / 255.0, a / 255.0))

    @classmethod
    def from_palette(
        cls,
        palette_name: str,
        position: float | int,
        amount: int | None = None,
    ) -> Color:
        """Create from a named matplotlib palette.

        Two modes:

        - **Continuous** (``amount`` omitted): *position* is a float in [0, 1].
        - **Discrete** (``amount`` provided): *position* is a 0-based index;
          the float position is computed as ``index / (amount - 1)``.

        The float position is clamped to [0, 1] before sampling.

        Args:
            palette_name: A matplotlib colormap name (e.g. ``'viridis'``).
            position: Float position in [0, 1] or integer index.
            amount: Total number of discrete colours; enables discrete mode.

        Raises:
            KeyError: If *palette_name* is not a known matplotlib colormap.
        """
        if amount is not None:
            pos = float(position) / float(amount - 1) if amount > 1 else 0.0
        else:
            pos = float(position)
        pos = min(1.0, max(0.0, pos))
        cmap = matplotlib.colormaps[palette_name]
        r, g, b, a = cmap(pos)
        return cls((float(r), float(g), float(b), float(a)))

    # -----------------------------------------------------------------------
    # Conversions
    # -----------------------------------------------------------------------

    def to_rgba(self) -> _RGBA:
        """Return the stored RGBA tuple with channels in [0, 1]."""
        return self._rgba

    def to_hex(self) -> str:
        """Return an eight-digit hex string ``'#RRGGBBAA'``."""
        r, g, b, a = self._rgba
        return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}{round(a * 255):02x}"

    def to_rgb(self) -> tuple[int, int, int]:
        """Return ``(R, G, B)`` integers in [0, 255], discarding alpha."""
        r, g, b, _ = self._rgba
        return (round(r * 255), round(g * 255), round(b * 255))

    def to_rgba255(self) -> tuple[int, int, int, int]:
        """Return ``(R, G, B, A)`` integers in [0, 255]."""
        r, g, b, a = self._rgba
        return (round(r * 255), round(g * 255), round(b * 255), round(a * 255))

    # -----------------------------------------------------------------------
    # Manipulation
    # -----------------------------------------------------------------------

    def blend(self, other: Color, alpha: float) -> Color:
        """Blend *self* with *other*, where *alpha* is the weight of *other*.

        All channels are clamped to [0, 1].

        Args:
            other: The color to blend toward.
            alpha: Weight of *other* in [0, 1].
        """
        r1, g1, b1, a1 = self._rgba
        r2, g2, b2, a2 = other._rgba
        w = 1.0 - alpha
        return Color(
            (
                min(1.0, max(0.0, w * r1 + alpha * r2)),
                min(1.0, max(0.0, w * g1 + alpha * g2)),
                min(1.0, max(0.0, w * b1 + alpha * b2)),
                min(1.0, max(0.0, w * a1 + alpha * a2)),
            )
        )

    def set_opacity(self, alpha: float) -> Color:
        """Return a new :class:`Color` with the same RGB but the given alpha.

        Args:
            alpha: New alpha value in [0, 1].
        """
        r, g, b, _ = self._rgba
        return Color((r, g, b, float(alpha)))

    def lighten(self, amount: float) -> Color:
        """Return a new :class:`Color` lightened by *amount*.

        Adds *amount* to each RGB channel and clamps to [0, 1]. Alpha is
        unchanged.

        Args:
            amount: Lightning amount in [0, 1].
        """
        r, g, b, a = self._rgba
        return Color(
            (
                min(1.0, max(0.0, r + amount)),
                min(1.0, max(0.0, g + amount)),
                min(1.0, max(0.0, b + amount)),
                a,
            )
        )

    # -----------------------------------------------------------------------
    # Dunder
    # -----------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Color):
            return NotImplemented
        return self._rgba == other._rgba

    def __hash__(self) -> int:
        return hash(self._rgba)

    def __repr__(self) -> str:
        r, g, b, a = self._rgba
        return f"Color(r={r:.3f}, g={g:.3f}, b={b:.3f}, a={a:.3f})"
