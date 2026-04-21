"""Scikit-learn estimator builder for datasetting pipelines."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy import ndarray
from pandas import DataFrame, Series

from fgx.datasetting.modeling.ModelBuilder import ModelBuilder


class SklearnModelBuilder(ModelBuilder):
    """Fit sklearn estimators and expose prediction callables."""

    def __init__(self, estimator: object, prediction_method: str | None = None) -> None:
        self._estimator = estimator
        self._prediction_method = prediction_method
        self._resolved_method: str | None = None

    def fit(self, X: DataFrame, y: Series, *, problem_type: str) -> ModelBuilder:
        """Fit estimator and resolve prediction method."""
        if problem_type not in {"classification", "regression"}:
            raise ValueError("problem_type must be 'classification' or 'regression'")
        if not hasattr(self._estimator, "fit"):
            raise ValueError("estimator must expose fit")

        self._estimator.fit(X, y)

        if self._prediction_method is not None:
            if not hasattr(self._estimator, self._prediction_method):
                raise ValueError(
                    f"Requested prediction method '{self._prediction_method}' is not supported"
                )
            self._resolved_method = self._prediction_method
            return self

        if problem_type == "classification" and hasattr(self._estimator, "predict_proba"):
            self._resolved_method = "predict_proba"
        else:
            if not hasattr(self._estimator, "predict"):
                raise ValueError("estimator must expose predict")
            self._resolved_method = "predict"

        return self

    def prediction_callable(self) -> Callable[[DataFrame | ndarray], ndarray]:
        """Return callable using resolved estimator prediction method."""
        if self._resolved_method is None:
            raise ValueError("Builder must be fit before requesting prediction_callable")
        resolved_method = self._resolved_method

        def _predict(X: DataFrame | ndarray) -> ndarray:
            method = getattr(self._estimator, resolved_method)
            return np.asarray(method(X))

        return _predict

    def class_names(self) -> list[str] | None:
        """Return class names when estimator exposes them."""
        if hasattr(self._estimator, "classes_"):
            return [str(value) for value in self._estimator.classes_.tolist()]
        return None
