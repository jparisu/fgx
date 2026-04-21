"""Bike-sharing dataset asset backed by repository CSV resource."""

from __future__ import annotations

from pathlib import Path

from pandas import read_csv

from fgx.datasetting.regressing.RegressionDatasetAsset import RegressionDatasetAsset


class BikeSharingDatasetAsset(RegressionDatasetAsset):
    """Load the bike-sharing regression dataset from resources."""

    def __init__(self, target_column: str = "cnt") -> None:
        resource_path = (
            Path(__file__).resolve().parents[4] / "resources" / "bike_sharing_molnar_dataset.csv"
        )
        dataframe = read_csv(resource_path)
        if target_column not in dataframe.columns:
            raise ValueError(f"Unknown target_column '{target_column}'")

        feature_data = dataframe.drop(columns=[target_column])
        target_data = dataframe[target_column]
        super().__init__(
            feature_data=feature_data,
            target_data=target_data,
            target_name=target_column,
            dataset_name="bike_sharing",
        )
