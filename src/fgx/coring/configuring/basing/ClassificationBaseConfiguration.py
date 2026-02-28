"""Classification-specific base configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.utilizing.decorating.cache import cache_method


@dataclass
class ClassificationBaseConfiguration(BaseConfiguration):
    """Configuration wrapper for classifiers exposing ``predict_proba``."""

    _classes: list[Any] | None = None

    def __init__(self, model: Any, df_X: pd.DataFrame, classes: list[Any] | None = None) -> None:
        """Initialize classification base configuration.

        Args:
            model: Classifier exposing ``predict`` and ``predict_proba``.
            df_X: Input feature dataframe.
            classes: Optional class labels aligned with probability columns.

        Returns:
            None
        """
        super().__init__(model=model, df_X=df_X)
        if classes is not None:
            self._classes = list(classes)
        elif hasattr(model, "classes_"):
            self._classes = list(model.classes_)
        else:
            self._classes = None

    def predict(self, df_X: pd.DataFrame) -> list[np.ndarray]:
        """Predict class probabilities and return one vector per class.

        Args:
            df_X: Input feature dataframe.

        Returns:
            list[np.ndarray]: Class probability vectors in class-order.

        Raises:
            ValueError: If probability output has invalid shape.
        """
        probabilities = np.asarray(self.model.predict_proba(df_X), dtype=float)
        if probabilities.ndim != 2:
            raise ValueError("predict_proba must return a 2D array of shape (n_samples, n_classes).")
        if probabilities.shape[0] != len(df_X):
            raise ValueError(
                "predict_proba row count must match input rows. "
                f"Got {probabilities.shape[0]} rows for {len(df_X)} rows."
            )
        return [probabilities[:, idx] for idx in range(probabilities.shape[1])]

    def classes(self) -> list[Any]:
        """Return class labels aligned with ``predict`` output order.

        Returns:
            list[Any]: Ordered class labels.
        """
        if self._classes is not None:
            return list(self._classes)

        if hasattr(self.model, "classes_"):
            self._classes = list(self.model.classes_)
            return list(self._classes)

        n_classes = len(self.predict(self.df_X.head(1)))
        self._classes = list(range(n_classes))
        return list(self._classes)

    @cache_method
    def get_real_predictions_by_class(self) -> dict[str, np.ndarray]:
        """Return real-dataset class probabilities keyed by class label.

        Returns:
            dict[str, np.ndarray]: Mapping from class label to probability vector.
        """
        probabilities = self.get_real_predictions()
        return {str(cls): probabilities[idx] for idx, cls in enumerate(self.classes())}

    def predict_by_class(self, df_X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return class probabilities keyed by class label.

        Args:
            df_X: Input feature dataframe.

        Returns:
            dict[str, np.ndarray]: Mapping from class label to probability vector.
        """
        probabilities = self.predict(df_X)
        return {str(cls): probabilities[idx] for idx, cls in enumerate(self.classes())}

    def check(self, throw: bool = True) -> bool:
        """Validate model and dataset compatibility for classification.

        Args:
            throw: If ``True``, raise an exception on invalid state.

        Returns:
            bool: ``True`` when valid, else ``False`` if ``throw=False``.
        """
        if self.model is None:
            if throw:
                raise ValueError("Model cannot be None.")
            return False

        if not isinstance(self.df_X, pd.DataFrame):
            if throw:
                raise ValueError("df_X must be a pandas DataFrame.")
            return False

        if not hasattr(self.model, "predict") or not hasattr(self.model, "predict_proba"):
            if throw:
                raise ValueError("Classification model must implement predict and predict_proba.")
            return False

        try:
            probabilities = np.asarray(self.model.predict_proba(self.df_X.head(1)))
        except Exception as exc:  # pragma: no cover - defensive path
            if throw:
                raise ValueError(f"The model and dataset are not compatible: {exc}") from exc
            return False

        if probabilities.ndim != 2:
            if throw:
                raise ValueError("predict_proba must return a 2D array.")
            return False

        if self._classes is not None and len(self._classes) != probabilities.shape[1]:
            if throw:
                raise ValueError("Provided classes length must match predict_proba output columns.")
            return False

        return True
