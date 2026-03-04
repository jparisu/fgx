"""Scikit-learn-like regression dummy model."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class DummyRegressionModel:
    """A minimal regression model wrapper exposing a ``predict`` method.

    This class is useful for tests and demos where a deterministic
    prediction function is needed without depending on a full estimator.
    """

    def __init__(self, model_prediction: Callable[[pd.DataFrame], NDArray[np.floating]]) -> None:
        """Initialize the model.

        Args:
            model_prediction: Callable used to generate predictions from input
                features as a ``pandas.DataFrame``.
        """
        self.model_prediction = model_prediction

    def predict(self, x: pd.DataFrame) -> NDArray[np.floating]:
        """Predict target values.

        Args:
            x: Input feature matrix.

        Returns:
            Model predictions as a NumPy array.

        Raises:
            ValueError: If returned predictions do not match input row count.
        """
        y_pred = np.asarray(self.model_prediction(x), dtype=float)
        if y_pred.ndim != 1:
            y_pred = y_pred.reshape(-1)
        if y_pred.shape[0] != len(x):
            raise ValueError(
                "Prediction function must return one value per input row. "
                f"Got {y_pred.shape[0]} predictions for {len(x)} rows."
            )
        return y_pred

    def __call__(self, *args, **kwds):
        """Alias for predict."""
        return self.predict(*args, **kwds)
