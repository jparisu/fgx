from __future__ import annotations

from fgx.datasetting.classifying import WineDatasetAsset


def test_wine_asset_exposes_expected_problem_and_target_column() -> None:
    asset = WineDatasetAsset()

    assert asset.problem_type() == "classification"
    assert asset.target_column() == "target"


def test_wine_asset_feature_target_sizes_match() -> None:
    asset = WineDatasetAsset()

    assert asset.feature_dataframe().shape[0] == asset.target_series().shape[0]


def test_wine_asset_reports_non_empty_class_names() -> None:
    asset = WineDatasetAsset()

    assert asset.class_names() is not None
    assert len(asset.class_names() or []) == 3


def test_wine_asset_full_dataframe_contains_target_column() -> None:
    asset = WineDatasetAsset()

    assert asset.target_column() in asset.full_dataframe().columns


def test_wine_asset_metadata_credits_forina() -> None:
    metadata = WineDatasetAsset().metadata()

    assert metadata.name == "wine"
    assert metadata.license == "CC-BY-4.0"
    assert "Forina" in metadata.citation
    assert metadata.task == "classification"
