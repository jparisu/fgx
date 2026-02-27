"""Continuous feature configuration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration


@dataclass
class ContinuousFeatureConfiguration(FeatureConfiguration):
    """Configuration for a numeric feature studied over a value grid."""

    def is_numeric(self) -> bool:
        """Return ``True`` for continuous features.

        Returns:
            bool: Always ``True``.
        """
        return True

    @classmethod
    def from_default(
        cls,
        base: BaseConfiguration,
        study_feature: str,
        *,
        bins: int = 50,
        padding: float = 0.0,
    ) -> ContinuousFeatureConfiguration:
        """Build a default numeric grid from observed min/max values.

        Args:
            base: Base model/data configuration.
            study_feature: Feature name used to build the value grid.
            bins: Number of grid points.
            padding: Relative range padding applied on both ends.

        Returns:
            ContinuousFeatureConfiguration: Generated feature configuration.
        """
        feature_series = base.df_X[study_feature]

        feature_max = float(feature_series.max())
        feature_min = float(feature_series.min())
        feature_range = feature_max - feature_min
        min_feature_value = feature_min - padding * feature_range
        max_feature_value = feature_max + padding * feature_range

        feature_values = np.linspace(min_feature_value, max_feature_value, bins)
        return cls(study_feature=study_feature, feature_values=feature_values)

    def intermediate_feature_values(self) -> np.ndarray:
        """Return midpoint values between consecutive configured grid values.

        Returns:
            np.ndarray: Intermediate values with length ``len(feature_values) - 1``.

        Raises:
            ValueError: If fewer than two feature values are configured.
        """
        if len(self.feature_values) <= 1:
            raise ValueError("At least two feature values are required to compute intermediate values.")
        return (self.feature_values[:-1] + self.feature_values[1:]) / 2

    def check(self, throw: bool = True) -> bool:
        """Validate continuous feature configuration.

        Args:
            throw: If ``True``, raise an exception on invalid state.

        Returns:
            bool: ``True`` when valid, else ``False`` if ``throw=False``.
        """
        if not isinstance(self.study_feature, str) or not self.study_feature.strip():
            if throw:
                raise ValueError("study_feature must be a non-empty string.")
            return False

        values = np.asarray(self.feature_values)
        if values.ndim != 1 or values.size < 2:
            if throw:
                raise ValueError("feature_values must be a 1D array with at least two values.")
            return False

        if not np.issubdtype(values.dtype, np.number):
            if throw:
                raise ValueError("Continuous feature_values must be numeric.")
            return False

        return True
