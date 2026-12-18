from __future__ import annotations

from fgx.datasetting.regressing import DiabetesDatasetAsset


def test_diabetes_asset_exposes_expected_problem_and_target_column() -> None:
    asset = DiabetesDatasetAsset()

    assert asset.problem_type() == "regression"
    assert asset.target_column() == "target"


def test_diabetes_asset_feature_target_sizes_match() -> None:
    asset = DiabetesDatasetAsset()

    assert asset.feature_dataframe().shape[0] == asset.target_series().shape[0]


def test_diabetes_asset_has_expected_feature_count_edge_case() -> None:
    asset = DiabetesDatasetAsset()

    assert len(asset.columns()) == 10


def test_diabetes_asset_full_dataframe_contains_target_column() -> None:
    asset = DiabetesDatasetAsset()

    assert asset.target_column() in asset.full_dataframe().columns


def test_diabetes_asset_metadata_credits_efron_et_al() -> None:
    metadata = DiabetesDatasetAsset().metadata()

    assert metadata.name == "diabetes"
    assert "Efron" in metadata.citation
    assert "scikit-learn" in metadata.license
