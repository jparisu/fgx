"""Regression-specialized dataset asset base class."""

from __future__ import annotations

from pandas import DataFrame, Series

from fgx.datasetting._shared import is_categorical_column, split_target
from fgx.datasetting.DatasetAsset import DatasetAsset


class RegressionDatasetAsset(DatasetAsset):
    """Base class for regression dataset assets.

    Args:
        feature_data: Input features, one column per feature.
        target_data: Numeric target, aligned with ``feature_data``.
        target_name: Name of the target column.
        dataset_name: Short dataset identifier.

    Raises:
        ValueError: If the row counts differ or a name is empty.
    """

    def __init__(
        self,
        feature_data: DataFrame,
        target_data: Series,
        *,
        target_name: str,
        dataset_name: str,
    ) -> None:
        """Initialize the asset (see the class docstring)."""
        super().__init__(
            feature_data=feature_data,
            target_data=target_data,
            problem="regression",
            target_name=target_name,
            dataset_name=dataset_name,
        )

    @classmethod
    def from_dataframe(
        cls,
        frame: DataFrame,
        target: str,
        *,
        dataset_name: str = "dataset",
    ) -> RegressionDatasetAsset:
        """Build an asset from one dataframe that holds features and target.

        Args:
            frame: Dataframe with the feature columns and the target column.
            target: Name of the target column in ``frame``.
            dataset_name: Short dataset identifier.

        Returns:
            A regression asset whose features are every other column.

        Raises:
            ValueError: If ``target`` is not a column of ``frame``, it is the
                only column, or it is not numeric.
        """
        features, values = split_target(frame, target)
        if is_categorical_column(values):
            raise ValueError(f"regression target '{target}' must be numeric")
        return RegressionDatasetAsset(
            feature_data=features,
            target_data=values,
            target_name=target,
            dataset_name=dataset_name,
        )
