"""Feature configuration abstractions for explanation grids."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class FeatureConfiguration(ABC):
    """Abstract description of one feature being studied.

    Attributes:
        study_feature: Feature column name.
        feature_values: Ordered values used to form the study grid dimension.
    """

    study_feature: str
    feature_values: np.ndarray

    @abstractmethod
    def is_numeric(self) -> bool:
        """Return whether this feature configuration is numeric.

        Returns:
            bool: ``True`` when numeric.
        """

    def is_categorical(self) -> bool:
        """Return whether this feature configuration is categorical.

        Returns:
            bool: ``True`` when categorical.
        """
        return not self.is_numeric()

    @abstractmethod
    def check(self, throw: bool = True) -> bool:
        """Validate feature configuration consistency.

        Args:
            throw: If ``True``, raise an exception on invalid state.

        Returns:
            bool: ``True`` when valid, else ``False`` if ``throw=False``.
        """
