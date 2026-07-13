"""Abstract styling-parameter base for data-plotting elements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Self

from fgx.visualizing.coloring import Color


class DataPlotterParameter(ABC):
    """Visual styling attributes for one :class:`DataPlotter` type.

    All attributes default to ``None`` (meaning "not set"). Backend renderers
    skip ``None`` values and let the backend apply its own defaults.

    Concrete subclasses declare their attributes in ``__init__`` (all defaulting
    to ``None``) and describe them through :meth:`attributes`. The generic
    machinery here (validation, dict construction, default merging, and backend
    kwarg conversion) operates over those declared attributes.
    """

    # ------------------------------------------------------------------
    # Declaration hooks (overridden by subclasses)
    # ------------------------------------------------------------------

    @classmethod
    @abstractmethod
    def attributes(cls) -> dict[str, type]:
        """Map each attribute name to its expected runtime type.

        Used for type validation in :meth:`update` and :meth:`from_dict`.
        """

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Map optional short-hand aliases to canonical attribute names.

        Defaults to no aliases; subclasses override to add short-hands such as
        ``'c'`` -> ``'color'``.
        """
        return {}

    @classmethod
    def _matplotlib_keys(cls) -> dict[str, str]:
        """Map attribute names to matplotlib kwarg names.

        Only attributes whose backend kwarg differs from the attribute name
        need an entry; unlisted attributes use their own name. An entry mapping
        to an empty string marks an attribute as handled by the element render
        method rather than emitted as a kwarg.
        """
        return {}

    @classmethod
    def _plotly_keys(cls) -> dict[str, str]:
        """Map attribute names to plotly kwarg names (see :meth:`_matplotlib_keys`)."""
        return {}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """Build an instance from a dict, resolving aliases before assignment."""
        instance = cls()
        instance.update(d)
        return instance

    def update(self, d: dict[str, Any]) -> None:
        """Set attributes from *d* in-place, resolving aliases and validating types."""
        aliases = self.aliases()
        attributes = self.attributes()
        for raw_key, value in d.items():
            key = aliases.get(raw_key, raw_key)
            if key not in attributes:
                raise KeyError(f"Unknown parameter attribute: {raw_key!r}")
            if value is not None:
                self._validate_type(key, value, attributes[key])
            setattr(self, key, value)

    def merge_defaults(self, other: DataPlotterParameter) -> Self:
        """Return a new instance using *self* as primary, *other* filling ``None`` gaps.

        Any attribute that is ``None`` in *self* is filled from *other*. Neither
        operand is mutated.
        """
        merged = type(self)()
        for name in self.attributes():
            value = getattr(self, name)
            if value is None:
                value = getattr(other, name, None)
            setattr(merged, name, value)
        return merged

    # ------------------------------------------------------------------
    # Backend conversion
    # ------------------------------------------------------------------

    def to_matplotlib(self) -> dict[str, Any]:
        """Return a kwargs dict for the matplotlib call, omitting ``None`` values."""
        return self._to_backend(self._matplotlib_keys(), self._color_to_matplotlib)

    def to_plotly(self) -> dict[str, Any]:
        """Return a kwargs dict for the plotly trace, omitting ``None`` values."""
        return self._to_backend(self._plotly_keys(), self._color_to_plotly)

    def _to_backend(
        self,
        key_map: dict[str, str],
        color_converter: Any,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name in self.attributes():
            value = getattr(self, name)
            if value is None:
                continue
            key = key_map.get(name, name)
            if key == "":
                continue
            result[key] = self._convert_value(value, color_converter)
        return result

    @staticmethod
    def _convert_value(value: Any, color_converter: Any) -> Any:
        if isinstance(value, Color):
            return color_converter(value)
        if isinstance(value, (list, tuple)) and any(isinstance(v, Color) for v in value):
            return [color_converter(v) if isinstance(v, Color) else v for v in value]
        return value

    @staticmethod
    def _color_to_matplotlib(color: Color) -> tuple[float, float, float, float]:
        return color.to_rgba()

    @staticmethod
    def _color_to_plotly(color: Color) -> str:
        r, g, b, a = color.to_rgba255()
        return f"rgba({r}, {g}, {b}, {a / 255.0:.3f})"

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_type(key: str, value: Any, expected: type) -> None:
        if expected is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{key!r} expects a float, got {type(value).__name__}")
            return
        if expected is Sequence:
            if isinstance(value, str) or not isinstance(value, Sequence):
                raise TypeError(f"{key!r} expects a sequence, got {type(value).__name__}")
            return
        if not isinstance(value, expected):
            raise TypeError(f"{key!r} expects {expected.__name__}, got {type(value).__name__}")
