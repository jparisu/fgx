"""Process-wide registry mapping colour names to RGBA tuples."""

from __future__ import annotations

from fgx.utilizing.structuring.GenericRegistry import GenericRegistry
from fgx.utilizing.structuring.GenericSingleton import GenericSingleton

_RGBA = tuple[float, float, float, float]


class ColorRegistry(GenericRegistry[_RGBA], GenericSingleton):
    """Registry of custom colour names, shared by the whole process.

    Every call ``ColorRegistry()`` returns the same registry (see
    :class:`~fgx.utilizing.structuring.GenericSingleton.GenericSingleton`), so
    a name registered once is known everywhere: :meth:`Color.from_name` looks
    custom names up here before asking matplotlib. Each value is an RGBA tuple
    of four floats in ``[0, 1]``. The registry starts empty.

    Examples:
        >>> ColorRegistry().register("brand", (0.2, 0.3, 0.4, 1.0))
        >>> ColorRegistry().get("brand")
        (0.2, 0.3, 0.4, 1.0)
        >>> ColorRegistry.reset_instance()
    """

    def __init__(self) -> None:
        """Initialize an empty registry of RGBA tuples."""
        super().__init__(tuple)
