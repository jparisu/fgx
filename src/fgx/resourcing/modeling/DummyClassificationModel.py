"""Scikit-learn-like classification dummy model."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class DummyClassificationModel:
    """A minimal probabilistic classifier exposing ``predict`` and ``predict_proba``."""

    def __init__(
        self,
        model_prediction_proba: Callable[[pd.DataFrame], NDArray[np.floating]],
        classes: Sequence[int | str] = (0, 1),
    ) -> None:
        """Initialize the classifier.

        Args:
            model_prediction_proba: Callable producing class probabilities with
                shape ``(n_samples, n_classes)``.
            classes: Ordered class labels matching columns in ``predict_proba``.

        Raises:
            ValueError: If ``classes`` is empty.
        """
        if len(classes) == 0:
            raise ValueError("classes must contain at least one class label.")

        self.model_prediction_proba = model_prediction_proba
        self.classes_ = np.asarray(classes)

    def predict_proba(self, x: pd.DataFrame) -> NDArray[np.floating]:
        """Predict class probabilities.

        Args:
            x: Input feature matrix.

        Returns:
            Class probabilities with shape ``(n_samples, n_classes)``.

        Raises:
            ValueError: If probability output shape is invalid.
        """
        proba = np.asarray(self.model_prediction_proba(x), dtype=float)
        if proba.ndim != 2:
            raise ValueError(
                "Prediction probability function must return a 2D array with shape (n_samples, n_classes)."
            )
        if proba.shape[0] != len(x):
            raise ValueError(
                "Probability output must contain one row per input sample. "
                f"Got {proba.shape[0]} rows for {len(x)} samples."
            )
        if proba.shape[1] != len(self.classes_):
            raise ValueError(
                "Probability output columns must match number of classes. "
                f"Got {proba.shape[1]} columns for {len(self.classes_)} classes."
            )
        return proba

    def predict(self, x: pd.DataFrame) -> NDArray[np.generic]:
        """Predict class labels using maximum class probability.

        Args:
            x: Input feature matrix.

        Returns:
            Predicted class labels.
        """
        proba = self.predict_proba(x)
        predicted_indexes = np.argmax(proba, axis=1)
        return self.classes_[predicted_indexes]

    def __call__(self, *args, **kwds):
        """Alias for predict."""
        return self.predict(*args, **kwds)
