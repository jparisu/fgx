"""Regression-specialized dataset asset base class."""

from __future__ import annotations

from pandas import DataFrame, Series

from fgx.datasetting.DatasetAsset import DatasetAsset


class RegressionDatasetAsset(DatasetAsset):
    """Base class for regression dataset assets."""

    def __init__(
        self,
        feature_data: DataFrame,
        target_data: Series,
        *,
        target_name: str,
        dataset_name: str,
    ) -> None:
        super().__init__(
            feature_data=feature_data,
            target_data=target_data,
            problem="regression",
            target_name=target_name,
            dataset_name=dataset_name,
        )
