"""Abstract backend canvas wrapper."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Canvas(ABC):
    """Thin wrapper around a backend axis/figure pair.

    A ``Canvas`` gives render methods a typed surface to draw onto. Callers own
    figure and axis creation; this wrapper only exposes persistence and display
    of an already-created backend object. No layout, styling, or tick
    configuration logic belongs here.
    """

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the wrapped figure to a file.

        Args:
            path: Destination file path.
        """

    @abstractmethod
    def show(self) -> None:
        """Display the wrapped figure."""
