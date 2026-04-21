from __future__ import annotations

import pytest

from fgx.datasetting.regressing import ToyRegressionDatasetAsset


def test_toy_regression_asset_builds_pandas_backed_dataset() -> None:
    asset = ToyRegressionDatasetAsset(n_samples=35, n_features=3, noise=0.2, random_state=13)

    assert asset.problem_type() == "regression"
    assert asset.feature_dataframe().shape == (35, 3)
    assert asset.target_series().shape == (35,)


def test_toy_regression_asset_full_dataframe_contains_target() -> None:
    asset = ToyRegressionDatasetAsset(n_samples=10, n_features=2, noise=0.0, random_state=5)

    assert asset.target_column() in asset.full_dataframe().columns


def test_toy_regression_asset_supports_single_sample_edge_case() -> None:
    asset = ToyRegressionDatasetAsset(n_samples=1, n_features=1, noise=0.0, random_state=1)

    assert asset.feature_dataframe().shape == (1, 1)
    assert asset.target_series().shape == (1,)


def test_toy_regression_asset_raises_for_invalid_feature_count() -> None:
    with pytest.raises(ValueError, match="n_features"):
        ToyRegressionDatasetAsset(n_samples=10, n_features=0)