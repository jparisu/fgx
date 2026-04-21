"""Categorical feature configuration helpers."""
# mypy: disable-error-code=override

from __future__ import annotations

import numpy as np
from pandas import DataFrame

from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration


class CategoricalFeatureConfiguration(FeatureConfiguration):
    """Feature configuration for categorical study features.

    The default constructor derives candidate values from the unique,
    non-missing values observed in the selected dataset column.
    """

    @classmethod
    def from_default(
        cls,
        dataset: DataFrame,
        feature: str,
    ) -> CategoricalFeatureConfiguration:
        """Build a categorical configuration from dataset-observed categories.

        The default candidate values are the unique non-missing values present
        in the selected dataset column, preserved in first-appearance order.

        Args:
            dataset: Reference dataset containing the categorical feature.
            feature: Name of the feature column to study.

        Raises:
            ValueError: If the feature is missing from the dataset or the
                selected column contains NaN values.
        """
        _validate_feature_column(dataset=dataset, feature=feature)
        values = np.asarray(dataset[feature].unique())
        return cls(study_feature=feature, feature_values=values)


def _validate_feature_column(dataset: DataFrame, feature: str) -> None:
    """Validate categorical feature availability and missing values."""
    if feature not in dataset.columns:
        raise ValueError(f"Feature '{feature}' is missing from the dataset")
    if dataset[feature].isna().any():
        raise ValueError(f"Feature '{feature}' contains NaN values")
