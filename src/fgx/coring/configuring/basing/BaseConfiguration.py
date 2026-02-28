"""Base model/data configuration for explainability workflows."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class BaseConfiguration(ABC):
    """Abstract pair of fitted model and feature dataset.

    Attributes:
        model: Fitted model-like object.
        df_X: Feature dataframe used for explanation generation.
    """

    model: Any
    df_X: pd.DataFrame

    def features(self) -> list[str]:
        """Return ordered feature names from ``df_X``.

        Returns:
            list[str]: Feature names.
        """
        return list(self.df_X.columns)

    @abstractmethod
    def check(self, throw: bool = True) -> bool:
        """Validate configuration consistency.

        Args:
            throw: If ``True``, raise an exception on invalid state.

        Returns:
            bool: ``True`` when valid, else ``False`` if ``throw=False``.
        """

    def get_real_predictions(self) -> list[np.ndarray]:
        """Return model predictions for the original dataset.

        Returns:
            list[np.ndarray]: Predicted output vectors.
        """
        return self.predict(self.df_X)

    @abstractmethod
    def predict(self, df_X: pd.DataFrame) -> list[np.ndarray]:
        """Predict output vectors for a given feature matrix.

        Args:
            df_X: Input feature dataframe.

        Returns:
            list[np.ndarray]: One output vector per model output channel.
        """
