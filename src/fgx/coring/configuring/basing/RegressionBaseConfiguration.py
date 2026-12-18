"""Regression-specific base configuration helpers."""

from __future__ import annotations

from collections.abc import Callable

from numpy import ndarray
from pandas import DataFrame

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration


class RegressionBaseConfiguration(BaseConfiguration):
    """Base configuration for regression models with a single target output."""

    def __init__(
        self,
        model: Callable[[DataFrame | ndarray], ndarray],
        dataset: DataFrame | ndarray,
    ) -> None:
        """Initialize the regression configuration.

        Args:
            model: Callable receiving a pandas DataFrame or NumPy array and
                returning a NumPy array with the regression output.
            dataset: Reference feature dataset used for cached predictions.
        """
        super().__init__(model=model, dataset=dataset)

    def classes(self) -> list[str]:
        """Return the regression target names.

        Returns:
            The single name ``["target"]``.
        """
        return ["target"]
