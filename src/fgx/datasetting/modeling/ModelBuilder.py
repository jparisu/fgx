"""Abstract model builder interface for datasetting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from numpy import ndarray
from pandas import DataFrame, Series


class ModelBuilder(ABC):
    """Define the shared fit/build contract for model builders."""

    @abstractmethod
    def fit(self, X: DataFrame, y: Series, *, problem_type: str) -> ModelBuilder:
        """Fit or validate internal model state."""
        raise NotImplementedError()

    @abstractmethod
    def prediction_callable(self) -> Callable[[DataFrame | ndarray], ndarray]:
        """Return prediction callable matching BaseConfiguration contract."""
        raise NotImplementedError()

    @abstractmethod
    def class_names(self) -> list[str] | None:
        """Return class-name metadata for classification outputs."""
        raise NotImplementedError()
