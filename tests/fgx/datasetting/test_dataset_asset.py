from __future__ import annotations

import pandas as pd

from fgx.datasetting import DatasetAsset


def test_dataset_asset_exposes_feature_target_and_full_dataframes() -> None:
    features = pd.DataFrame({"x": [1.0, 2.0], "z": [3.0, 4.0]})
    target = pd.Series([10.0, 20.0], name="target")
    asset = DatasetAsset(
        feature_data=features,
        target_data=target,
        problem="regression",
        target_name="target",
        dataset_name="demo",
    )

    assert asset.feature_dataframe().shape == (2, 2)
    assert asset.target_series().shape == (2,)
    assert asset.full_dataframe().shape == (2, 3)


def test_dataset_asset_reports_columns_target_and_problem() -> None:
    features = pd.DataFrame({"x": [1], "y": [2]})
    target = pd.Series([0], name="label")
    asset = DatasetAsset(
        feature_data=features,
        target_data=target,
        problem="classification",
        target_name="label",
        dataset_name="tiny",
    )

    assert asset.columns() == ["x", "y"]
    assert asset.target_column() == "label"
    assert asset.problem_type() == "classification"
    assert asset.name() == "tiny"


def test_dataset_asset_feature_dataframe_is_returned_as_copy() -> None:
    features = pd.DataFrame({"x": [1.0, 2.0]})
    target = pd.Series([1.0, 2.0], name="target")
    asset = DatasetAsset(
        feature_data=features,
        target_data=target,
        problem="regression",
        target_name="target",
        dataset_name="copy-check",
    )

    returned = asset.feature_dataframe()
    returned.loc[0, "x"] = 100.0

    assert asset.feature_dataframe().loc[0, "x"] == 1.0


def test_dataset_asset_allows_empty_rows_with_consistent_schema() -> None:
    features = pd.DataFrame({"x": pd.Series([], dtype=float)})
    target = pd.Series([], dtype=float, name="target")
    asset = DatasetAsset(
        feature_data=features,
        target_data=target,
        problem="regression",
        target_name="target",
        dataset_name="empty",
    )

    assert asset.feature_dataframe().empty
    assert asset.target_series().empty
    assert list(asset.full_dataframe().columns) == ["x", "target"]
