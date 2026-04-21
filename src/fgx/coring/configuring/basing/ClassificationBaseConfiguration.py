"""Classification-specific base configuration helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy import ndarray
from pandas import DataFrame

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration


class ClassificationBaseConfiguration(BaseConfiguration):
    """Base configuration for classification models.

    When explicit ``class_names`` are not provided, the class labels are
    inferred from the model output width. A one-dimensional output yields a
    single ``"class_0"`` label, while a two-dimensional output with ``K``
    columns yields ``"class_0"`` through ``"class_{K-1}"``.
    """

    def __init__(
        self,
        model: Callable[[DataFrame | ndarray], ndarray],
        dataset: DataFrame | ndarray,
        class_names: list[str] | None = None,
    ) -> None:
        """Initialize the classification configuration.

        Args:
            model: Callable receiving a pandas DataFrame or NumPy array and
                returning classification scores or probabilities as an ndarray.
            dataset: Reference feature dataset used to infer prediction shape.
            class_names: Optional explicit class labels. When omitted, labels
                are inferred from the model output shape on ``dataset``.
        """
        super().__init__(model=model, dataset=dataset)
        self._class_names = class_names

    def classes(self) -> list[str]:
        """Return the class names for the configured classification model."""
        if self._class_names is not None:
            return list(self._class_names)

        predictions = np.asarray(self.model(self.dataset))
        if predictions.ndim <= 1:
            class_count = 1
        else:
            class_count = int(predictions.shape[1])

        self._class_names = [f"class_{index}" for index in range(class_count)]
        return list(self._class_names)
