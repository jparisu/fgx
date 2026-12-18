from __future__ import annotations

from fgx.datasetting.classifying import BreastCancerDatasetAsset


def test_breast_cancer_asset_exposes_expected_problem_type() -> None:
    asset = BreastCancerDatasetAsset()

    assert asset.problem_type() == "classification"


def test_breast_cancer_asset_feature_target_sizes_match() -> None:
    asset = BreastCancerDatasetAsset()

    assert asset.feature_dataframe().shape[0] == asset.target_series().shape[0]


def test_breast_cancer_asset_class_names_match_dataset_semantics() -> None:
    asset = BreastCancerDatasetAsset()

    assert asset.class_names() == ["malignant", "benign"]


def test_breast_cancer_asset_exposes_target_in_full_dataframe() -> None:
    asset = BreastCancerDatasetAsset()

    assert asset.target_column() in asset.full_dataframe().columns


def test_breast_cancer_asset_metadata_credits_wolberg_street_mangasarian() -> None:
    metadata = BreastCancerDatasetAsset().metadata()

    assert metadata.name == "breast_cancer"
    assert metadata.license == "CC-BY-4.0"
    for author in ("Street", "Wolberg", "Mangasarian"):
        assert author in metadata.citation
