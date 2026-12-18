from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erf

from fgx.datasetting.classifying import ToyClassificationDatasetAsset
from fgx.mathing.randoming import RandomGenerator, set_seed

# --- sweet path ---


def test_default_construction_feature_column_names() -> None:
    asset = ToyClassificationDatasetAsset()

    assert list(asset.feature_dataframe().columns) == ["x1", "x2", "x3"]


def test_default_construction_target_column_is_y() -> None:
    asset = ToyClassificationDatasetAsset()

    assert asset.target_column() == "y"
    assert "y" in asset.full_dataframe().columns


def test_default_construction_shape() -> None:
    asset = ToyClassificationDatasetAsset(n=60)

    assert asset.feature_dataframe().shape == (60, 3)
    assert asset.target_series().shape == (60,)


def test_problem_type_is_classification() -> None:
    asset = ToyClassificationDatasetAsset(n=10)

    assert asset.problem_type() == "classification"


def test_target_is_binary() -> None:
    asset = ToyClassificationDatasetAsset(n=100, rng=42)
    unique = set(asset.target_series().unique())

    assert unique <= {0, 1}


def test_class_names_are_fixed() -> None:
    asset = ToyClassificationDatasetAsset(n=10)

    assert asset.class_names() == ["class_0", "class_1"]


def test_seed_reproducibility() -> None:
    a = ToyClassificationDatasetAsset(n=50, rng=9)
    b = ToyClassificationDatasetAsset(n=50, rng=9)

    np.testing.assert_array_equal(a.feature_dataframe().values, b.feature_dataframe().values)
    np.testing.assert_array_equal(a.target_series().values, b.target_series().values)


def test_different_seeds_give_different_data() -> None:
    a = ToyClassificationDatasetAsset(n=50, rng=1)
    b = ToyClassificationDatasetAsset(n=50, rng=2)

    assert not np.allclose(a.feature_dataframe().values, b.feature_dataframe().values)


def test_high_threshold_reduces_class_1_count() -> None:
    low = ToyClassificationDatasetAsset(n=200, rng=42, threshold=-100.0)
    high = ToyClassificationDatasetAsset(n=200, rng=42, threshold=100.0)

    assert low.target_series().sum() > high.target_series().sum()


def test_threshold_zero_gives_roughly_balanced_classes() -> None:
    asset = ToyClassificationDatasetAsset(n=500, rng=42, threshold=0.0)
    counts = asset.target_series().value_counts()

    # neither class should be entirely absent with balanced default function
    assert 0 in counts.index
    assert 1 in counts.index


def test_target_derived_from_threshold_on_regression_signal() -> None:
    # With threshold=-1e9 all samples must be class 1; with 1e9 all class 0
    all_ones = ToyClassificationDatasetAsset(n=50, rng=0, threshold=-1e9)
    all_zeros = ToyClassificationDatasetAsset(n=50, rng=0, threshold=1e9)

    assert all_ones.target_series().sum() == 50
    assert all_zeros.target_series().sum() == 0


def test_custom_f_changes_target() -> None:
    default_asset = ToyClassificationDatasetAsset(n=100, rng=5, threshold=0.0)
    custom_asset = ToyClassificationDatasetAsset(
        n=100, rng=5, threshold=0.0, f=lambda x1, x2, x3: -x1 - x2 - x3
    )

    # With negated function the class distribution should differ
    assert not np.array_equal(
        default_asset.target_series().values,
        custom_asset.target_series().values,
    )


def test_noise_can_shift_class_labels() -> None:
    # High noise should change at least some labels compared to no noise
    no_noise = ToyClassificationDatasetAsset(n=200, rng=42, noise=0.0)
    with_noise = ToyClassificationDatasetAsset(n=200, rng=42, noise=50.0)

    assert not np.array_equal(
        no_noise.target_series().values,
        with_noise.target_series().values,
    )


# --- edge cases ---


def test_single_sample() -> None:
    asset = ToyClassificationDatasetAsset(n=1, rng=0)

    assert asset.feature_dataframe().shape == (1, 3)
    assert asset.target_series().shape == (1,)


def test_none_seed_runs_without_error() -> None:
    asset = ToyClassificationDatasetAsset(n=10, rng=None)

    assert asset.feature_dataframe().shape[0] == 10


# --- error cases ---


def test_invalid_n_raises() -> None:
    with pytest.raises(ValueError, match="n"):
        ToyClassificationDatasetAsset(n=0)


def test_negative_n_raises() -> None:
    with pytest.raises(ValueError, match="n"):
        ToyClassificationDatasetAsset(n=-3)


def test_invalid_noise_raises() -> None:
    with pytest.raises(ValueError, match="noise"):
        ToyClassificationDatasetAsset(noise=-1.0)


def test_corr_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="corr"):
        ToyClassificationDatasetAsset(corr=2.0)


def test_invalid_distribution_value_raises() -> None:
    with pytest.raises(ValueError):
        ToyClassificationDatasetAsset(distribution=-0.5)


# --- randomness through fgx's RandomGenerator ---


def test_rng_accepts_random_generator_instance() -> None:
    a = ToyClassificationDatasetAsset(n=40, rng=RandomGenerator(11))
    b = ToyClassificationDatasetAsset(n=40, rng=RandomGenerator(11))

    np.testing.assert_array_equal(a.feature_dataframe().values, b.feature_dataframe().values)


def test_rng_none_is_reproducible_after_set_seed() -> None:
    set_seed(123)
    a = ToyClassificationDatasetAsset(n=30, rng=None)
    set_seed(123)
    b = ToyClassificationDatasetAsset(n=30, rng=None)
    set_seed(42)

    np.testing.assert_array_equal(a.feature_dataframe().values, b.feature_dataframe().values)


def test_integer_rng_matches_numpy_generator_stream_of_that_seed() -> None:
    # RandomGenerator(seed) wraps Generator(PCG64(seed)), the stream numpy's
    # default_rng(seed) gives, so integer seeds keep the data of fgx < 1.0.
    asset = ToyClassificationDatasetAsset(n=25, rng=5, corr=0.3, distribution=0.0)
    z = np.random.default_rng(5).multivariate_normal([0.0, 0.0], [[1.0, 0.3], [0.3, 1.0]], 25)
    expected_x1 = -np.pi + 0.5 * (1.0 + erf(z[:, 0] / np.sqrt(2.0))) * 2.0 * np.pi

    np.testing.assert_allclose(asset.feature_dataframe()["x1"].to_numpy(), expected_x1)


def test_metadata_describes_generated_data() -> None:
    metadata = ToyClassificationDatasetAsset(n=5, rng=0).metadata()

    assert metadata.name == "toy_classification"
    assert metadata.target == "y"
    assert metadata.license == "MIT"
    assert "Distribution-Aware Feature Response Explanations" in metadata.citation


def test_invalid_rng_type_raises() -> None:
    with pytest.raises(TypeError, match="rng"):
        ToyClassificationDatasetAsset(n=5, rng="seed")  # type: ignore[arg-type]
