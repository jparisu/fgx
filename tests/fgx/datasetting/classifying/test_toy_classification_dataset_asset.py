from __future__ import annotations

import numpy as np
import pytest

from fgx.datasetting.classifying import ToyClassificationDatasetAsset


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
    asset = ToyClassificationDatasetAsset(n=100, seed=42)
    unique = set(asset.target_series().unique())

    assert unique <= {0, 1}


def test_class_names_are_fixed() -> None:
    asset = ToyClassificationDatasetAsset(n=10)

    assert asset.class_names() == ["class_0", "class_1"]


def test_seed_reproducibility() -> None:
    a = ToyClassificationDatasetAsset(n=50, seed=9)
    b = ToyClassificationDatasetAsset(n=50, seed=9)

    np.testing.assert_array_equal(a.feature_dataframe().values, b.feature_dataframe().values)
    np.testing.assert_array_equal(a.target_series().values, b.target_series().values)


def test_different_seeds_give_different_data() -> None:
    a = ToyClassificationDatasetAsset(n=50, seed=1)
    b = ToyClassificationDatasetAsset(n=50, seed=2)

    assert not np.allclose(a.feature_dataframe().values, b.feature_dataframe().values)


def test_high_threshold_reduces_class_1_count() -> None:
    low = ToyClassificationDatasetAsset(n=200, seed=42, threshold=-100.0)
    high = ToyClassificationDatasetAsset(n=200, seed=42, threshold=100.0)

    assert low.target_series().sum() > high.target_series().sum()


def test_threshold_zero_gives_roughly_balanced_classes() -> None:
    asset = ToyClassificationDatasetAsset(n=500, seed=42, threshold=0.0)
    counts = asset.target_series().value_counts()

    # neither class should be entirely absent with balanced default function
    assert 0 in counts.index
    assert 1 in counts.index


def test_target_derived_from_threshold_on_regression_signal() -> None:
    # With threshold=-1e9 all samples must be class 1; with 1e9 all class 0
    all_ones = ToyClassificationDatasetAsset(n=50, seed=0, threshold=-1e9)
    all_zeros = ToyClassificationDatasetAsset(n=50, seed=0, threshold=1e9)

    assert all_ones.target_series().sum() == 50
    assert all_zeros.target_series().sum() == 0


def test_custom_f_changes_target() -> None:
    default_asset = ToyClassificationDatasetAsset(n=100, seed=5, threshold=0.0)
    custom_asset = ToyClassificationDatasetAsset(
        n=100, seed=5, threshold=0.0, f=lambda x1, x2, x3: -x1 - x2 - x3
    )

    # With negated function the class distribution should differ
    assert not np.array_equal(
        default_asset.target_series().values,
        custom_asset.target_series().values,
    )


def test_noise_can_shift_class_labels() -> None:
    # High noise should change at least some labels compared to no noise
    no_noise = ToyClassificationDatasetAsset(n=200, seed=42, noise=0.0)
    with_noise = ToyClassificationDatasetAsset(n=200, seed=42, noise=50.0)

    assert not np.array_equal(
        no_noise.target_series().values,
        with_noise.target_series().values,
    )


# --- edge cases ---


def test_single_sample() -> None:
    asset = ToyClassificationDatasetAsset(n=1, seed=0)

    assert asset.feature_dataframe().shape == (1, 3)
    assert asset.target_series().shape == (1,)


def test_none_seed_runs_without_error() -> None:
    asset = ToyClassificationDatasetAsset(n=10, seed=None)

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
