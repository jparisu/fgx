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

        Raises:
            TypeError: If ``model`` is not callable.
            ValueError: If the dataset has no rows or repeats a column name.
        """
        super().__init__(model=model, dataset=dataset)

    def classes(self) -> list[str]:
        """Return the regression target names.

        Returns:
            The single name ``["target"]``.
        """
        return ["target"]

    def _non_numeric_message(self, example: str) -> str:
        """Return the error message of a regression model that returned non-numbers.

        Args:
            example: One of the returned values, as text.

        Returns:
            The message, which points classifiers to
            :class:`~fgx.coring.configuring.basing.ClassificationBaseConfiguration`.
        """
        return (
            f"The regression model returned non-numeric values such as {example!r}. "
            "A regression model must return numbers; for a classifier, use "
            "ClassificationBaseConfiguration with classifier.predict_proba."
        )
