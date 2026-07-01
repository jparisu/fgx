from __future__ import annotations

from math import pi

import numpy as np
import pytest

from fgx.datasetting.regressing import ToyRegressionDatasetAsset


# --- sweet path ---


def test_default_construction_feature_column_names() -> None:
    asset = ToyRegressionDatasetAsset()

    assert list(asset.feature_dataframe().columns) == ["x1", "x2", "x3"]


def test_default_construction_target_column_is_y() -> None:
    asset = ToyRegressionDatasetAsset()

    assert asset.target_column() == "y"
    assert "y" in asset.full_dataframe().columns


def test_default_construction_shape() -> None:
    asset = ToyRegressionDatasetAsset(n=80)

    assert asset.feature_dataframe().shape == (80, 3)
    assert asset.target_series().shape == (80,)


def test_problem_type_is_regression() -> None:
    asset = ToyRegressionDatasetAsset(n=10)

    assert asset.problem_type() == "regression"


def test_seed_reproducibility() -> None:
    a = ToyRegressionDatasetAsset(n=50, seed=7)
    b = ToyRegressionDatasetAsset(n=50, seed=7)

    np.testing.assert_array_equal(a.feature_dataframe().values, b.feature_dataframe().values)
    np.testing.assert_array_equal(a.target_series().values, b.target_series().values)


def test_different_seeds_give_different_data() -> None:
    a = ToyRegressionDatasetAsset(n=50, seed=1)
    b = ToyRegressionDatasetAsset(n=50, seed=2)

    assert not np.allclose(a.feature_dataframe().values, b.feature_dataframe().values)


def test_custom_f_changes_target() -> None:
    asset_default = ToyRegressionDatasetAsset(n=40, seed=0, noise=0.0)
    asset_custom = ToyRegressionDatasetAsset(n=40, seed=0, noise=0.0, f=lambda x1, x2, x3: x3)

    assert not np.allclose(
        asset_default.target_series().values,
        asset_custom.target_series().values,
    )


def test_noise_zero_produces_deterministic_target() -> None:
    a = ToyRegressionDatasetAsset(n=30, seed=5, noise=0.0)
    b = ToyRegressionDatasetAsset(n=30, seed=5, noise=0.0)

    np.testing.assert_array_equal(a.target_series().values, b.target_series().values)


def test_noise_adds_variance_to_target() -> None:
    no_noise = ToyRegressionDatasetAsset(n=200, seed=3, noise=0.0)
    with_noise = ToyRegressionDatasetAsset(n=200, seed=3, noise=5.0)

    assert with_noise.target_series().std() > no_noise.target_series().std()


def test_positive_corr_produces_positive_x1_x2_correlation() -> None:
    asset = ToyRegressionDatasetAsset(n=500, seed=42, corr=0.9, distribution=0.0)
    df = asset.feature_dataframe()
    observed_corr = df["x1"].corr(df["x2"])

    assert observed_corr > 0.7


def test_negative_corr_produces_negative_x1_x2_correlation() -> None:
    asset = ToyRegressionDatasetAsset(n=500, seed=42, corr=-0.9, distribution=0.0)
    df = asset.feature_dataframe()
    observed_corr = df["x1"].corr(df["x2"])

    assert observed_corr < -0.7


def test_uniform_distribution_stays_within_limits() -> None:
    lo, hi = -1.0, 1.0
    asset = ToyRegressionDatasetAsset(n=300, seed=0, distribution=0.0, x_limits=(lo, hi))
    df = asset.feature_dataframe()

    assert df["x1"].min() >= lo
    assert df["x1"].max() <= hi
    assert df["x2"].min() >= lo
    assert df["x2"].max() <= hi
    assert df["x3"].min() >= lo
    assert df["x3"].max() <= hi


def test_per_feature_limits_dict() -> None:
    limits = {"x1": (-1.0, 0.0), "x2": (0.0, 1.0), "x3": (-2.0, 2.0)}
    asset = ToyRegressionDatasetAsset(n=200, seed=1, distribution=0.0, x_limits=limits)
    df = asset.feature_dataframe()

    assert df["x1"].min() >= -1.0 and df["x1"].max() <= 0.0
    assert df["x2"].min() >= 0.0 and df["x2"].max() <= 1.0
    assert df["x3"].min() >= -2.0 and df["x3"].max() <= 2.0


# --- edge cases ---


def test_single_sample() -> None:
    asset = ToyRegressionDatasetAsset(n=1, seed=0)

    assert asset.feature_dataframe().shape == (1, 3)
    assert asset.target_series().shape == (1,)


def test_none_seed_runs_without_error() -> None:
    asset = ToyRegressionDatasetAsset(n=10, seed=None)

    assert asset.feature_dataframe().shape[0] == 10


def test_zero_corr_x1_x2_are_uncorrelated() -> None:
    asset = ToyRegressionDatasetAsset(n=500, seed=42, corr=0.0)
    df = asset.feature_dataframe()
    observed_corr = abs(df["x1"].corr(df["x2"]))

    assert observed_corr < 0.2


# --- error cases ---


def test_invalid_n_raises() -> None:
    with pytest.raises(ValueError, match="n"):
        ToyRegressionDatasetAsset(n=0)


def test_negative_n_raises() -> None:
    with pytest.raises(ValueError, match="n"):
        ToyRegressionDatasetAsset(n=-5)


def test_invalid_noise_raises() -> None:
    with pytest.raises(ValueError, match="noise"):
        ToyRegressionDatasetAsset(noise=-0.1)


def test_corr_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="corr"):
        ToyRegressionDatasetAsset(corr=1.5)


def test_corr_below_minus_one_raises() -> None:
    with pytest.raises(ValueError, match="corr"):
        ToyRegressionDatasetAsset(corr=-1.5)


def test_invalid_distribution_value_raises() -> None:
    with pytest.raises(ValueError):
        ToyRegressionDatasetAsset(distribution=1.5)


def test_invalid_x_limits_raises() -> None:
    with pytest.raises(ValueError):
        ToyRegressionDatasetAsset(x_limits=(1.0, -1.0))
