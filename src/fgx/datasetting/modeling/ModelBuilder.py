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
        """Fit or validate internal model state.

        Args:
            X: Training features.
            y: Training target.
            problem_type: ``"classification"`` or ``"regression"``.

        Returns:
            The builder itself.
        """
        raise NotImplementedError()

    @abstractmethod
    def prediction_callable(self) -> Callable[[DataFrame | ndarray], ndarray]:
        """Return prediction callable matching BaseConfiguration contract.

        Returns:
            A callable mapping a feature frame to a prediction array
            (``(n,)`` for regression, ``(n, n_classes)`` for class
            probabilities).
        """
        raise NotImplementedError()

    @abstractmethod
    def class_names(self) -> list[str] | None:
        """Return class-name metadata for classification outputs.

        Returns:
            Class names in prediction-column order, or ``None`` when unknown.
        """
        raise NotImplementedError()

    def model(self) -> object:
        """Return the fitted model object.

        Builders that wrap a richer object (for example a scikit-learn
        estimator) override this to return it. The default returns
        :meth:`prediction_callable`.

        Returns:
            The fitted model.
        """
        return self.prediction_callable()
