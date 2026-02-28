"""Regression-specific base configuration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration


@dataclass
class RegressionBaseConfiguration(BaseConfiguration):
    """Configuration wrapper for regression models exposing ``predict``."""

    def predict(self, df_X: pd.DataFrame) -> list[np.ndarray]:
        """Predict regression output as one target vector.

        Args:
            df_X: Input feature dataframe.

        Returns:
            list[np.ndarray]: Single-element list with regression predictions.

        Raises:
            ValueError: If prediction length does not match input row count.
        """
        predictions = np.asarray(self.model.predict(df_X), dtype=float).reshape(-1)
        if predictions.shape[0] != len(df_X):
            raise ValueError(
                "Regression model prediction length must match number of input rows. "
                f"Got {predictions.shape[0]} predictions for {len(df_X)} rows."
            )
        return [predictions]

    def check(self, throw: bool = True) -> bool:
        """Validate model and dataset compatibility for regression.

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

        if not hasattr(self.model, "predict"):
            if throw:
                raise ValueError("Regression model must implement a predict method.")
            return False

        try:
            _ = np.asarray(self.model.predict(self.df_X.head(1)))
        except Exception as exc:  # pragma: no cover - defensive path
            if throw:
                raise ValueError(f"The model and dataset are not compatible: {exc}") from exc
            return False

        return True
