from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erf

from fgx.datasetting.regressing import ToyRegressionDatasetAsset
from fgx.mathing.randoming import RandomGenerator, set_seed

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
    a = ToyRegressionDatasetAsset(n=50, rng=7)
    b = ToyRegressionDatasetAsset(n=50, rng=7)

    np.testing.assert_array_equal(a.feature_dataframe().values, b.feature_dataframe().values)
    np.testing.assert_array_equal(a.target_series().values, b.target_series().values)


def test_different_seeds_give_different_data() -> None:
    a = ToyRegressionDatasetAsset(n=50, rng=1)
    b = ToyRegressionDatasetAsset(n=50, rng=2)

    assert not np.allclose(a.feature_dataframe().values, b.feature_dataframe().values)


def test_custom_f_changes_target() -> None:
    asset_default = ToyRegressionDatasetAsset(n=40, rng=0, noise=0.0)
    asset_custom = ToyRegressionDatasetAsset(n=40, rng=0, noise=0.0, f=lambda x1, x2, x3: x3)

    assert not np.allclose(
        asset_default.target_series().values,
        asset_custom.target_series().values,
    )


def test_noise_zero_produces_deterministic_target() -> None:
    a = ToyRegressionDatasetAsset(n=30, rng=5, noise=0.0)
    b = ToyRegressionDatasetAsset(n=30, rng=5, noise=0.0)

    np.testing.assert_array_equal(a.target_series().values, b.target_series().values)


def test_noise_adds_variance_to_target() -> None:
    no_noise = ToyRegressionDatasetAsset(n=200, rng=3, noise=0.0)
    with_noise = ToyRegressionDatasetAsset(n=200, rng=3, noise=5.0)

    assert with_noise.target_series().std() > no_noise.target_series().std()


def test_positive_corr_produces_positive_x1_x2_correlation() -> None:
    asset = ToyRegressionDatasetAsset(n=500, rng=42, corr=0.9, distribution=0.0)
    df = asset.feature_dataframe()
    observed_corr = df["x1"].corr(df["x2"])

    assert observed_corr > 0.7


def test_negative_corr_produces_negative_x1_x2_correlation() -> None:
    asset = ToyRegressionDatasetAsset(n=500, rng=42, corr=-0.9, distribution=0.0)
    df = asset.feature_dataframe()
    observed_corr = df["x1"].corr(df["x2"])

    assert observed_corr < -0.7


def test_uniform_distribution_stays_within_limits() -> None:
    lo, hi = -1.0, 1.0
    asset = ToyRegressionDatasetAsset(n=300, rng=0, distribution=0.0, x_limits=(lo, hi))
    df = asset.feature_dataframe()

    assert df["x1"].min() >= lo
    assert df["x1"].max() <= hi
    assert df["x2"].min() >= lo
    assert df["x2"].max() <= hi
    assert df["x3"].min() >= lo
    assert df["x3"].max() <= hi


def test_per_feature_limits_dict() -> None:
    limits = {"x1": (-1.0, 0.0), "x2": (0.0, 1.0), "x3": (-2.0, 2.0)}
    asset = ToyRegressionDatasetAsset(n=200, rng=1, distribution=0.0, x_limits=limits)
    df = asset.feature_dataframe()

    assert df["x1"].min() >= -1.0 and df["x1"].max() <= 0.0
    assert df["x2"].min() >= 0.0 and df["x2"].max() <= 1.0
    assert df["x3"].min() >= -2.0 and df["x3"].max() <= 2.0


# --- edge cases ---


def test_single_sample() -> None:
    asset = ToyRegressionDatasetAsset(n=1, rng=0)

    assert asset.feature_dataframe().shape == (1, 3)
    assert asset.target_series().shape == (1,)


def test_none_seed_runs_without_error() -> None:
    asset = ToyRegressionDatasetAsset(n=10, rng=None)

    assert asset.feature_dataframe().shape[0] == 10


def test_zero_corr_x1_x2_are_uncorrelated() -> None:
    asset = ToyRegressionDatasetAsset(n=500, rng=42, corr=0.0)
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


# --- randomness through fgx's RandomGenerator ---


def test_rng_accepts_random_generator_instance() -> None:
    a = ToyRegressionDatasetAsset(n=40, rng=RandomGenerator(11))
    b = ToyRegressionDatasetAsset(n=40, rng=RandomGenerator(11))

    np.testing.assert_array_equal(a.feature_dataframe().values, b.feature_dataframe().values)


def test_rng_none_is_reproducible_after_set_seed() -> None:
    set_seed(123)
    a = ToyRegressionDatasetAsset(n=30, rng=None)
    set_seed(123)
    b = ToyRegressionDatasetAsset(n=30, rng=None)
    set_seed(42)

    np.testing.assert_array_equal(a.feature_dataframe().values, b.feature_dataframe().values)


def test_integer_rng_matches_numpy_generator_stream_of_that_seed() -> None:
    # RandomGenerator(seed) wraps Generator(PCG64(seed)), the stream numpy's
    # default_rng(seed) gives, so integer seeds keep the data of fgx < 1.0.
    asset = ToyRegressionDatasetAsset(n=25, rng=5, corr=0.3, distribution=0.0)
    z = np.random.default_rng(5).multivariate_normal([0.0, 0.0], [[1.0, 0.3], [0.3, 1.0]], 25)
    expected_x1 = -np.pi + 0.5 * (1.0 + erf(z[:, 0] / np.sqrt(2.0))) * 2.0 * np.pi

    np.testing.assert_allclose(asset.feature_dataframe()["x1"].to_numpy(), expected_x1)


def test_metadata_describes_generated_data() -> None:
    metadata = ToyRegressionDatasetAsset(n=5, rng=0).metadata()

    assert metadata.name == "toy_regression"
    assert metadata.target == "y"
    assert metadata.license == "MIT"
    assert "Distribution-Aware Feature Response Explanations" in metadata.citation


def test_invalid_rng_type_raises() -> None:
    with pytest.raises(TypeError, match="rng"):
        ToyRegressionDatasetAsset(n=5, rng="seed")  # type: ignore[arg-type]
