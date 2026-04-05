"""Shared interface for locality calculators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

# pylint: disable=invalid-name


class Locality(ABC):
    """Define the common call interface for locality calculators."""

    @abstractmethod
    def apply(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate the locality calculator."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate function-style calls to :meth:`apply`."""
        return self.apply(*args, **kwargs)
