from __future__ import annotations

import pytest

from fgx.datasetting.classifying import ToyClassificationDatasetAsset


def test_toy_classification_asset_builds_pandas_backed_dataset() -> None:
    asset = ToyClassificationDatasetAsset(n_samples=40, n_features=3, n_classes=3, random_state=7)

    assert asset.problem_type() == "classification"
    assert asset.feature_dataframe().shape == (40, 3)
    assert asset.target_series().shape == (40,)


def test_toy_classification_asset_reports_class_names() -> None:
    asset = ToyClassificationDatasetAsset(n_samples=30, n_features=2, n_classes=2, random_state=11)

    assert asset.class_names() == ["class_0", "class_1"]


def test_toy_classification_asset_supports_single_sample_edge_case() -> None:
    asset = ToyClassificationDatasetAsset(n_samples=1, n_features=2, n_classes=2, random_state=3)

    assert asset.feature_dataframe().shape[0] == 1
    assert asset.target_series().shape[0] == 1


def test_toy_classification_asset_raises_for_invalid_sample_count() -> None:
    with pytest.raises(ValueError, match="n_samples"):
        ToyClassificationDatasetAsset(n_samples=0, n_features=2, n_classes=2)