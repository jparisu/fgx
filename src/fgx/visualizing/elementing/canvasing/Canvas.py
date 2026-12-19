"""Abstract backend canvas wrapper."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class Canvas(ABC):
    """Thin wrapper around a backend axis/figure pair.

    A ``Canvas`` gives render methods a typed surface to draw onto. Callers own
    figure and axis creation; this wrapper only exposes export (to a file or to
    in-memory bytes) and display of an already-created backend object. No
    layout, styling, or tick configuration logic belongs here.
    """

    @abstractmethod
    def save(self, path: str | os.PathLike[str]) -> None:
        """Persist the wrapped figure to a file, choosing the format from its suffix.

        Args:
            path: Destination file path; its suffix (e.g. ``.png``, ``.svg``,
                ``.html``) selects the output format.
        """

    @abstractmethod
    def to_bytes(self, format: str = "png", **kwargs: Any) -> bytes:
        """Export the wrapped figure in memory.

        Args:
            format: Output format name (e.g. ``"png"``, ``"svg"``, ``"pdf"``),
                case-insensitive, with or without a leading dot.
            **kwargs: Backend-specific export options.

        Returns:
            The encoded figure.
        """

    @abstractmethod
    def show(self) -> None:
        """Display the wrapped figure."""

    @staticmethod
    def _normalize_format(format: str) -> str:
        """Return ``format`` lower-cased and without a leading dot."""
        return format.strip().lower().lstrip(".")

    @staticmethod
    def _suffix_format(path: str | os.PathLike[str]) -> str:
        """Return the lower-cased file suffix of ``path`` without its dot.

        Returns ``""`` when ``path`` has no suffix or is not a path (a file
        object, for example).
        """
        if not isinstance(path, str | os.PathLike):
            return ""
        return Path(path).suffix.lower().lstrip(".")
