"""Tests of the validation runner: folds, randomness, reductions and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fgx._validating import ValidationConfiguration, ValidationRunner, ValidationSuite
from fgx._validating.reporting import RegressionReport, Report
from fgx._validating.ValidationRunner import _split_indices
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import Locality, UniformLocality
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.randoming import RandomGenerator, set_seed


def _base(values: list[float], other: list[float] | None = None) -> RegressionBaseConfiguration:
    columns = {"x": values, "z": other if other is not None else [0.0] * len(values)}
    return RegressionBaseConfiguration(
        model=lambda X: X["x"].to_numpy(dtype=float) + X["z"].to_numpy(dtype=float),
        dataset=pd.DataFrame(columns),
    )


def _configuration(
    base: RegressionBaseConfiguration,
    *,
    locality: Locality | object = None,
    k: int = -1,
    statistic: str = "mean",
    shuffle: bool = True,
    rng: RandomGenerator | int | None = None,
) -> ValidationConfiguration:
    grid = np.unique(np.asarray(base.dataset["x"], dtype=float))  # type: ignore[index]
    return ValidationConfiguration(
        base_configuration=base,
        locality=locality if locality is not None else UniformLocality(),  # type: ignore[arg-type]
        feature_configurations=[NumericalFeatureConfiguration("x", grid)],
        k=k,
        statistic=statistic,
        shuffle=shuffle,
        rng=rng,
    )


# --- _split_indices ---


def test_split_indices_leave_one_out_is_never_shuffled() -> None:
    folds = _split_indices(4, -1, shuffle=True, rng=0)

    assert [fold.tolist() for fold in folds] == [[0], [1], [2], [3]]


def test_split_indices_without_shuffle_gives_contiguous_folds() -> None:
    folds = _split_indices(6, 3, shuffle=False)

    assert [fold.tolist() for fold in folds] == [[0, 1], [2, 3], [4, 5]]


def test_split_indices_shuffle_uses_the_rng_permutation() -> None:
    permutation = RandomGenerator(5).permutation(10)
    expected = [np.sort(fold).tolist() for fold in np.array_split(permutation, 2)]

    folds = _split_indices(10, 2, shuffle=True, rng=5)

    assert [fold.tolist() for fold in folds] == expected
    assert sorted(np.concatenate(folds).tolist()) == list(range(10))


def test_split_indices_drops_empty_folds_when_k_exceeds_rows() -> None:
    folds = _split_indices(2, 5, shuffle=True, rng=0)

    assert len(folds) == 2


def test_split_indices_rejects_invalid_rng() -> None:
    with pytest.raises(TypeError, match="rng"):
        _split_indices(4, 2, shuffle=True, rng="seed")  # type: ignore[arg-type]


# --- shuffled k-fold through the runner ---


def test_k_fold_runs_are_reproducible_with_an_integer_seed() -> None:
    base = _base([float(value) for value in range(12)])

    first = ValidationRunner().run(_configuration(base, k=3, rng=7))[0]
    second = ValidationRunner().run(_configuration(base, k=3, rng=7))[0]

    np.testing.assert_array_equal(first.feature_coords("x"), second.feature_coords("x"))
    np.testing.assert_array_equal(first.explanation_values(), second.explanation_values())


def test_k_fold_shuffle_changes_the_held_out_order() -> None:
    base = _base([float(value) for value in range(12)])

    shuffled = ValidationRunner().run(_configuration(base, k=3, rng=7))[0]
    contiguous = ValidationRunner().run(_configuration(base, k=3, shuffle=False))[0]

    assert contiguous.feature_coords("x").tolist() == [float(value) for value in range(12)]
    assert shuffled.feature_coords("x").tolist() != contiguous.feature_coords("x").tolist()
    assert sorted(shuffled.feature_coords("x").tolist()) == [float(value) for value in range(12)]


def test_default_rng_folds_are_reproducible_after_set_seed() -> None:
    base = _base([float(value) for value in range(9)])

    set_seed(3)
    first = ValidationRunner().run(_configuration(base, k=3))[0]
    set_seed(3)
    second = ValidationRunner().run(_configuration(base, k=3))[0]
    set_seed(42)

    np.testing.assert_array_equal(first.feature_coords("x"), second.feature_coords("x"))


def test_suite_configurations_share_the_same_folds() -> None:
    base = _base([float(value) for value in range(10)])
    feature = [NumericalFeatureConfiguration("x", np.arange(10, dtype=float))]
    suite = ValidationSuite.from_product(
        base_configurations=[base],
        localities=[UniformLocality(), GaussianKernel(Bandwidth.from_diagonal([1.0, 1.0]))],
        feature_configurations=[feature],
        ks=[2],
        statistics=["mean"],
        rng=RandomGenerator(1),
    )

    reports = ValidationRunner().run(suite)

    np.testing.assert_array_equal(reports[0].feature_coords("x"), reports[1].feature_coords("x"))


# --- reductions ---


def test_mean_explanation_is_the_locality_weighted_average_of_virtual_predictions() -> None:
    values = [0.0, 1.0, 2.0, 4.0]
    other = [1.0, -1.0, 0.5, 2.0]
    kernel = GaussianKernel(Bandwidth.from_diagonal([1.0, 1.0]))
    configuration = _configuration(_base(values, other), locality=kernel, k=-1)

    report = ValidationRunner().run(configuration)[0]

    # Held-out row 0 (x=0, z=1); training rows 1..3; grid = every x value.
    grid = np.asarray(values)
    train_z = np.asarray(other[1:])
    virtual = np.array([[g, z] for g in grid for z in train_z])
    point = np.array([0.0, 1.0])
    weights = np.array([kernel.locality(point, row) for row in virtual])
    predictions = virtual[:, 0] + virtual[:, 1]
    expected = float(np.sum(weights * predictions) / np.sum(weights))

    assert report.explanation_values()[0] == pytest.approx(expected)
    assert report.weight_sums()[0] == pytest.approx(float(np.sum(weights)))


def test_median_statistic_returns_weighted_median() -> None:
    configuration = _configuration(_base([0.0, 1.0, 2.0, 10.0]), statistic="median", k=-1)

    report = ValidationRunner().run(configuration)[0]

    # Uniform weights: the median of the virtual predictions over the grid.
    assert report.explanation_values()[0] == pytest.approx(1.0)


def test_mode_statistic_returns_most_weighted_value() -> None:
    values = [0.0, 1.0, 2.0, 3.0]
    other = [1.0, 0.0, -1.0, 0.0]
    kernel = GaussianKernel(Bandwidth.from_diagonal([1.0, 1.0]))
    configuration = _configuration(_base(values, other), locality=kernel, statistic="mode")

    report = ValidationRunner().run(configuration)[0]

    # Held-out row 0 (x=0, z=1): virtual predictions g + z repeat across rows,
    # so the mode is the prediction with the largest summed kernel weight.
    virtual = np.array([[g, z] for g in values for z in other[1:]])
    weights = np.array([kernel.locality(np.array([0.0, 1.0]), row) for row in virtual])
    predictions = virtual.sum(axis=1)
    candidates = np.unique(predictions)
    totals = [weights[predictions == candidate].sum() for candidate in candidates]

    assert report.explanation_values()[0] == pytest.approx(candidates[int(np.argmax(totals))])


def test_classification_run_returns_probability_vectors() -> None:
    dataset = pd.DataFrame({"x": [0.0, 0.25, 0.75, 1.0]})
    base = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((1.0 - X["x"].to_numpy(), X["x"].to_numpy())),
        dataset=dataset,
        class_names=["neg", "pos"],
    )
    configuration = ValidationConfiguration(
        base_configuration=base,
        locality=UniformLocality(),
        feature_configurations=[NumericalFeatureConfiguration("x", np.array([0.0, 1.0]))],
        k=2,
        statistic="mean",
        rng=0,
    )

    report = ValidationRunner().run(configuration)[0]

    assert report.explanation_values().shape == (4, 2)
    np.testing.assert_allclose(report.explanation_values().sum(axis=1), 1.0)


# --- array datasets and errors ---


def test_array_dataset_feature_coordinates_use_the_named_column() -> None:
    dataset = np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]])
    base = RegressionBaseConfiguration(model=lambda X: np.asarray(X)[:, 1], dataset=dataset)
    configuration = ValidationConfiguration(
        base_configuration=base,
        locality=UniformLocality(),
        feature_configurations=[NumericalFeatureConfiguration("feature_1", np.array([1.0, 3.0]))],
        k=-1,
        statistic="mean",
    )

    report = ValidationRunner().run(configuration)[0]

    assert report.feature_coords("feature_1").tolist() == [1.0, 2.0, 3.0]


def test_text_columns_raise_a_clear_error() -> None:
    base = RegressionBaseConfiguration(
        model=lambda X: X["x"].to_numpy(dtype=float),
        dataset=pd.DataFrame({"x": [0.0, 1.0, 2.0], "color": ["a", "b", "a"]}),
    )
    configuration = ValidationConfiguration(
        base_configuration=base,
        locality=UniformLocality(),
        feature_configurations=[NumericalFeatureConfiguration("x", np.array([0.0, 2.0]))],
        k=-1,
        statistic="mean",
    )

    with pytest.raises(ValueError, match="numeric"):
        ValidationRunner().run(configuration)


# --- persistence ---


def test_save_path_writes_one_report_per_configuration(tmp_path: Path) -> None:
    suite = ValidationSuite.from_product(
        base_configurations=[_base([0.0, 1.0, 2.0, 3.0])],
        localities=[UniformLocality()],
        feature_configurations=[[NumericalFeatureConfiguration("x", np.array([0.0, 3.0]))]],
        ks=[-1, 2],
        statistics=["mean"],
        rng=0,
    )

    reports = ValidationRunner().run(suite, save_path=tmp_path / "reports", verbose=False)

    files = sorted(path.name for path in (tmp_path / "reports").iterdir())
    assert files == ["configuration_0.npz", "configuration_1.npz"]
    loaded = Report.load(tmp_path / "reports" / "configuration_1.npz")
    assert isinstance(loaded, RegressionReport)
    np.testing.assert_allclose(loaded.explanation_values(), reports[1].explanation_values())
    np.testing.assert_allclose(loaded.feature_coords("x"), reports[1].feature_coords("x"))
