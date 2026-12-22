from __future__ import annotations

from fgx.datasetting.classifying import IrisDatasetAsset


def test_iris_asset_exposes_expected_problem_and_columns() -> None:
    asset = IrisDatasetAsset()

    assert asset.problem_type() == "classification"
    assert len(asset.columns()) == 4
    assert asset.target_column() == "target"


def test_iris_asset_has_non_empty_feature_and_target_data() -> None:
    asset = IrisDatasetAsset()

    assert asset.feature_dataframe().shape[0] > 0
    assert asset.target_series().shape[0] == asset.feature_dataframe().shape[0]


def test_iris_asset_class_names_align_with_target_labels() -> None:
    asset = IrisDatasetAsset()

    assert asset.class_names() == ["setosa", "versicolor", "virginica"]


def test_iris_asset_returns_defensive_dataframe_copies() -> None:
    asset = IrisDatasetAsset()
    first = asset.feature_dataframe()
    first.iloc[0, 0] = -999.0

    assert asset.feature_dataframe().iloc[0, 0] != -999.0


def test_iris_asset_metadata_credits_fisher_and_uci() -> None:
    metadata = IrisDatasetAsset().metadata()

    assert metadata.name == "iris"
    assert metadata.license == "CC-BY-4.0"
    assert "Fisher" in metadata.citation
    assert metadata.source_url.startswith("https://archive.ics.uci.edu/")
    assert metadata.categorical_features == ()
