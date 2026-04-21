"""Abstract feature-configuration container for explanation feature selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy import ndarray


class FeatureConfiguration(ABC):
    """Store one feature to study and the candidate values to assign to it.

    This base container keeps the public state shared by categorical and
    numerical feature configurations: the feature name being studied and the
    one-dimensional array of candidate values that may be assigned to it.
    """

    def __init__(self, study_feature: str, feature_values: ndarray) -> None:
        """Initialize the feature configuration.

        Args:
            study_feature: Name of the feature to study.
            feature_values: One-dimensional array of candidate values for the
                studied feature.

        Raises:
            ValueError: If ``study_feature`` is empty, or if ``feature_values``
                is not one-dimensional or empty.
        """
        if study_feature == "":
            raise ValueError("study_feature must not be empty")

        values = np.asarray(feature_values)
        if values.ndim != 1:
            raise ValueError("feature_values must be one-dimensional")
        if values.size == 0:
            raise ValueError("feature_values must not be empty")

        self.study_feature = study_feature
        self.feature_values = values

    @classmethod
    @abstractmethod
    def from_default(cls, *args: object, **kwargs: object) -> Self:
        """Build a configuration from dataset-derived defaults."""
