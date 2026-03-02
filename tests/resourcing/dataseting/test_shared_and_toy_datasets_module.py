import math

import numpy as np
import pandas as pd
import pytest

from fgx.mathing.randoming.RandomGenerator import RandomGenerator
from fgx.resourcing.dataseting._shared import (
    ensure_rng,
    normal_cdf,
    rescale_to_limits,
    sample_1d,
    validate_limits,
    validate_use_columns,
)
from fgx.resourcing.dataseting.classification import toy_classification_dataset
from fgx.resourcing.dataseting.regression import toy_regression_dataset


def test_validate_limits_and_columns() -> None:
    assert validate_limits((-1.0, 1.0), "x") == (-1.0, 1.0)

    with pytest.raises(ValueError, match="exactly two"):
        validate_limits((1.0,), "x")

    with pytest.raises(ValueError, match="finite high > low"):
        validate_limits((2.0, 1.0), "x")

    assert validate_use_columns(None, ("a", "target"), "target") == ["a", "target"]

    with pytest.raises(ValueError, match="must include target"):
        validate_use_columns(("a",), ("a", "target"), "target")


def test_random_helpers() -> None:
    rng = RandomGenerator(seed=10)
    assert isinstance(ensure_rng(rng), RandomGenerator)
    assert isinstance(ensure_rng(None), RandomGenerator)

    sampled = sample_1d(10, (-1.0, 1.0), 0.0, rng)
    assert np.all(sampled == pytest.approx(0.0))

    sampled_uniform = sample_1d(20, (-2.0, 2.0), 1.0, rng)
    assert np.min(sampled_uniform) >= -2.0
    assert np.max(sampled_uniform) <= 2.0

    with pytest.raises(ValueError, match="uniformity"):
        sample_1d(5, (0.0, 1.0), 1.5, rng)

    rescaled = rescale_to_limits(np.array([1.0, 2.0, 3.0]), (-5.0, 5.0))
    assert np.min(rescaled) == pytest.approx(-5.0)
    assert np.max(rescaled) == pytest.approx(5.0)

    cdf = normal_cdf(np.array([-1.0, 0.0, 1.0]))
    assert np.all(np.diff(cdf) > 0)


def test_toy_regression_dataset() -> None:
    rng = RandomGenerator(seed=42)
    x, y = toy_regression_dataset(
        n_samples=1000,
        x1_limits=(-math.pi, math.pi),
        x2_limits=(-2.0, 2.0),
        y_limits=(-1.0, 1.0),
        rng=rng,
        uniformity_x1=0.5,
        uniformity_x2=0.7,
        correlation=-0.4,
        x3_balance=0.3,
        x3_correlation=0.7,
    )

    assert list(x.columns) == ["x1", "x2", "x3"]
    assert len(x) == len(y) == 1000
    assert y.name == "y"
    assert float(y.min()) >= -1.0
    assert float(y.max()) <= 1.0
    assert set(np.unique(x["x3"])).issubset({0, 1})
    assert float(np.mean(x["x3"])) == pytest.approx(0.3, abs=0.07)
    assert float(np.corrcoef(np.asarray(x["x1"], dtype=float), np.asarray(x["x3"], dtype=float))[0, 1]) > 0.2

    with pytest.raises(ValueError, match="n_samples"):
        toy_regression_dataset(n_samples=0)

    with pytest.raises(ValueError, match="correlation"):
        toy_regression_dataset(correlation=2.0)

    with pytest.raises(ValueError, match="x3_balance"):
        toy_regression_dataset(x3_balance=-0.1)


def test_toy_regression_dataset_target_function_backwards_compatibility() -> None:
    x, y = toy_regression_dataset(
        n_samples=30,
        rng=RandomGenerator(seed=7),
        target_function=lambda x1, x2: np.zeros_like(x1, dtype=float),
    )
    assert list(x.columns) == ["x1", "x2", "x3"]
    assert np.all(y.to_numpy() == pytest.approx(0.0))


def test_toy_classification_dataset() -> None:
    x, y = toy_classification_dataset(
        n_samples=200,
        rng=RandomGenerator(seed=123),
        x3_balance=0.65,
        x3_correlation=0.4,
        threshold_proportion=0.6,
    )
    assert isinstance(x, pd.DataFrame)
    assert list(x.columns) == ["x1", "x2", "x3"]
    assert set(np.unique(x["x3"])).issubset({0, 1})
    assert float(np.mean(x["x3"])) == pytest.approx(0.65, abs=0.12)
    assert set(y.unique()).issubset({0, 1})
    assert y.name == "y"

    with pytest.raises(ValueError, match="threshold_proportion"):
        toy_classification_dataset(threshold_proportion=-0.1)
