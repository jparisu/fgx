"""Abstract grid dimension."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any


class PlotDimension(ABC):
    """An ordered, named set of entries bound to one grid axis.

    A dimension contributes one part of a ``(technique, feature, dataset)``
    coordinate. Concrete subclasses declare their :meth:`kind`.
    """

    def __init__(self, entries: Sequence[Any]) -> None:
        """Store the ordered entries.

        Args:
            entries: The values along this dimension (at least one).

        Raises:
            ValueError: If ``entries`` is empty.
        """
        items = list(entries)
        if not items:
            raise ValueError("a dimension must have at least one entry")
        self._entries = items

    @abstractmethod
    def kind(self) -> str:
        """Return the coordinate kind: ``technique``, ``feature`` or ``dataset``."""

    def entries(self) -> list[Any]:
        """Return the ordered entries."""
        return self._entries

    def size(self) -> int:
        """Return the number of entries."""
        return len(self._entries)

    def label(self, index: int) -> str:
        """Return a display label for the entry at ``index``."""
        return str(self._entries[index])
