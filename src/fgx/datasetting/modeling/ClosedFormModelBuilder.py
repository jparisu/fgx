"""Closed-form callable builder for datasetting pipelines."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy import ndarray
from pandas import DataFrame, Series

from fgx.datasetting.modeling.ModelBuilder import ModelBuilder


class ClosedFormModelBuilder(ModelBuilder):
    """Wrap an explicit callable as a model builder."""

    def __init__(
        self,
        predict_function: Callable[[DataFrame | ndarray], ndarray],
        class_names: list[str] | None = None,
    ) -> None:
        self._predict_function = predict_function
        self._class_names = class_names

    def fit(self, X: DataFrame, y: Series, *, problem_type: str) -> ModelBuilder:
        """Validate callable compatibility without training state."""
        _ = y
        if problem_type not in {"classification", "regression"}:
            raise ValueError("problem_type must be 'classification' or 'regression'")
        predictions = np.asarray(self._predict_function(X))
        if predictions.ndim == 0:
            raise ValueError("predict_function must return an array-like output")
        return self

    def prediction_callable(self) -> Callable[[DataFrame | ndarray], ndarray]:
        """Return wrapped prediction callable."""

        def _predict(X: DataFrame | ndarray) -> ndarray:
            return np.asarray(self._predict_function(X))

        return _predict

    def class_names(self) -> list[str] | None:
        """Return configured class names metadata."""
        if self._class_names is None:
            return None
        return list(self._class_names)
