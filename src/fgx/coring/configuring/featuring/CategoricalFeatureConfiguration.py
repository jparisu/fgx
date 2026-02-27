"""Categorical feature configuration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration


@dataclass
class CategoricalFeatureConfiguration(FeatureConfiguration):
    """Configuration for a categorical feature studied over explicit categories."""

    categories: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Populate categories from feature values when omitted.

        Returns:
            None
        """
        if self.categories is None:
            self.categories = np.asarray(self.feature_values)

    def is_numeric(self) -> bool:
        """Return ``False`` for categorical features.

        Returns:
            bool: Always ``False``.
        """
        return False

    @classmethod
    def from_default(
        cls,
        base: BaseConfiguration,
        study_feature: str,
    ) -> CategoricalFeatureConfiguration:
        """Build a categorical configuration from unique dataset values.

        Args:
            base: Base model/data configuration.
            study_feature: Feature name used to extract categories.

        Returns:
            CategoricalFeatureConfiguration: Generated feature configuration.
        """
        categories = np.asarray(base.df_X[study_feature].unique())
        return cls(study_feature=study_feature, feature_values=categories, categories=categories)

    def check(self, throw: bool = True) -> bool:
        """Validate categorical feature configuration.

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
        if values.ndim != 1 or values.size < 1:
            if throw:
                raise ValueError("feature_values must be a non-empty 1D array.")
            return False

        categories = np.asarray(self.categories)
        if categories.ndim != 1 or categories.size != values.size:
            if throw:
                raise ValueError("categories must be a 1D array with the same length as feature_values.")
            return False

        return True
