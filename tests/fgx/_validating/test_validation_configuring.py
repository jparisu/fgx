from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from fgx._validating import ValidationConfiguration, ValidationSuite
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import Locality
from fgx.mathing.randoming import RandomGenerator, set_seed


class DummyLocality(Locality):
    def locality(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return 1.0

    def max_locality(self) -> float:
        return 1.0


def _base_configuration() -> RegressionBaseConfiguration:
    dataset = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [10.0, 20.0, 30.0],
        }
    )
    return RegressionBaseConfiguration(
        model=lambda X: X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float),
        dataset=dataset,
    )


def _feature_configuration() -> NumericalFeatureConfiguration:
    return NumericalFeatureConfiguration("x", np.array([1.0, 2.0]))


def _locality_factory(_: RegressionBaseConfiguration) -> Locality:
    return DummyLocality()


def test_validation_configuration_accepts_plain_locality_instance() -> None:
    configuration = ValidationConfiguration(
        base_configuration=_base_configuration(),
        locality=DummyLocality(),
        feature_configurations=[_feature_configuration()],
        k=2,
        statistic="mean",
    )

    assert configuration.k == 2
    assert configuration.statistic == "mean"


def test_validation_configuration_accepts_locality_factory_callable() -> None:
    configuration = ValidationConfiguration(
        base_configuration=_base_configuration(),
        locality=_locality_factory,
        feature_configurations=[_feature_configuration()],
        k=-1,
        statistic="median",
    )

    assert callable(configuration.locality)
    assert configuration.k == -1


def test_validation_configuration_raises_on_empty_feature_configurations() -> None:
    with pytest.raises(ValueError, match="feature_configurations"):
        ValidationConfiguration(
            base_configuration=_base_configuration(),
            locality=DummyLocality(),
            feature_configurations=[],
            k=2,
            statistic="mean",
        )


def test_validation_configuration_raises_on_unsupported_statistic() -> None:
    with pytest.raises(ValueError, match="statistic"):
        ValidationConfiguration(
            base_configuration=_base_configuration(),
            locality=DummyLocality(),
            feature_configurations=[_feature_configuration()],
            k=2,
            statistic="average",
        )


@pytest.mark.parametrize("k", [0, -2])
def test_validation_configuration_raises_on_invalid_k(k: int) -> None:
    with pytest.raises(ValueError, match="k"):
        ValidationConfiguration(
            base_configuration=_base_configuration(),
            locality=DummyLocality(),
            feature_configurations=[_feature_configuration()],
            k=k,
            statistic="mode",
        )


def test_validation_configuration_defaults_nn_fields() -> None:
    configuration = ValidationConfiguration(
        base_configuration=_base_configuration(),
        locality=DummyLocality(),
        feature_configurations=[_feature_configuration()],
        k=2,
        statistic="mean",
    )

    assert configuration.nn_k_values == (1,)
    assert configuration.nn_distance == "euclidean"


def test_validation_configuration_accepts_custom_nn_k_values() -> None:
    configuration = ValidationConfiguration(
        base_configuration=_base_configuration(),
        locality=DummyLocality(),
        feature_configurations=[_feature_configuration()],
        k=2,
        statistic="mean",
        nn_k_values=(1, 3, 5),
    )

    assert configuration.nn_k_values == (1, 3, 5)


def test_validation_configuration_raises_on_invalid_nn_k_values() -> None:
    with pytest.raises(ValueError, match="nn_k_values"):
        ValidationConfiguration(
            base_configuration=_base_configuration(),
            locality=DummyLocality(),
            feature_configurations=[_feature_configuration()],
            k=2,
            statistic="mean",
            nn_k_values=(),
        )


def test_validation_configuration_raises_on_unsupported_nn_distance() -> None:
    with pytest.raises(ValueError, match="nn_distance"):
        ValidationConfiguration(
            base_configuration=_base_configuration(),
            locality=DummyLocality(),
            feature_configurations=[_feature_configuration()],
            k=2,
            statistic="mean",
            nn_distance="manhattan",
        )


def test_validation_suite_from_product_length_matches_cartesian_product() -> None:
    suite = ValidationSuite.from_product(
        base_configurations=[_base_configuration(), _base_configuration()],
        localities=[DummyLocality(), _locality_factory],
        feature_configurations=[[_feature_configuration()], [_feature_configuration()]],
        ks=[-1, 3, 5],
        statistics=["mean", "median"],
    )

    assert len(suite) == 2 * 2 * 2 * 3 * 2


def test_validation_suite_from_product_covers_expected_combinations() -> None:
    base_a = _base_configuration()
    base_b = _base_configuration()
    feature_a = [_feature_configuration()]
    feature_b = [_feature_configuration()]
    localities: list[Locality | Callable[[RegressionBaseConfiguration], Locality]] = [
        DummyLocality(),
        _locality_factory,
    ]

    suite = ValidationSuite.from_product(
        base_configurations=[base_a, base_b],
        localities=localities,
        feature_configurations=[feature_a, feature_b],
        ks=[2],
        statistics=["mean", "mode"],
    )

    combinations = {
        (
            id(configuration.base_configuration),
            not isinstance(configuration.locality, Locality),
            tuple(feature.study_feature for feature in configuration.feature_configurations),
            configuration.k,
            configuration.statistic,
        )
        for configuration in suite
    }

    assert (id(base_a), False, ("x",), 2, "mean") in combinations
    assert (id(base_b), True, ("x",), 2, "mode") in combinations


def test_validation_suite_iterates_in_deterministic_product_order() -> None:
    base_a = _base_configuration()
    base_b = _base_configuration()

    suite = ValidationSuite.from_product(
        base_configurations=[base_a, base_b],
        localities=[DummyLocality(), _locality_factory],
        feature_configurations=[[_feature_configuration()]],
        ks=[-1, 2],
        statistics=["mean"],
    )

    observed = [
        (
            id(configuration.base_configuration),
            not isinstance(configuration.locality, Locality),
            configuration.k,
            configuration.statistic,
        )
        for configuration in suite
    ]

    expected = [
        (id(base_a), False, -1, "mean"),
        (id(base_a), False, 2, "mean"),
        (id(base_a), True, -1, "mean"),
        (id(base_a), True, 2, "mean"),
        (id(base_b), False, -1, "mean"),
        (id(base_b), False, 2, "mean"),
        (id(base_b), True, -1, "mean"),
        (id(base_b), True, 2, "mean"),
    ]

    assert observed == expected


# --- shuffle and rng ---


def test_validation_configuration_defaults_shuffle_and_rng() -> None:
    configuration = ValidationConfiguration(
        base_configuration=_base_configuration(),
        locality=DummyLocality(),
        feature_configurations=[_feature_configuration()],
        k=2,
        statistic="mean",
    )

    assert configuration.shuffle is True
    assert configuration.rng is None


def test_validation_configuration_accepts_seed_and_generator() -> None:
    generator = RandomGenerator(3)
    seeded = ValidationConfiguration(
        base_configuration=_base_configuration(),
        locality=DummyLocality(),
        feature_configurations=[_feature_configuration()],
        k=2,
        statistic="mean",
        shuffle=False,
        rng=5,
    )
    with_generator = ValidationConfiguration(
        base_configuration=_base_configuration(),
        locality=DummyLocality(),
        feature_configurations=[_feature_configuration()],
        k=2,
        statistic="mean",
        rng=generator,
    )

    assert (seeded.shuffle, seeded.rng) == (False, 5)
    assert with_generator.rng is generator


def test_validation_configuration_rejects_non_bool_shuffle() -> None:
    with pytest.raises(ValueError, match="shuffle"):
        ValidationConfiguration(
            base_configuration=_base_configuration(),
            locality=DummyLocality(),
            feature_configurations=[_feature_configuration()],
            k=2,
            statistic="mean",
            shuffle=1,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(("rng", "error"), [("seed", TypeError), (-1, ValueError)])
def test_validation_configuration_rejects_invalid_rng(rng: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        ValidationConfiguration(
            base_configuration=_base_configuration(),
            locality=DummyLocality(),
            feature_configurations=[_feature_configuration()],
            k=2,
            statistic="mean",
            rng=rng,  # type: ignore[arg-type]
        )


def _suite(ks: list[int], **kwargs: object) -> ValidationSuite:
    return ValidationSuite.from_product(
        base_configurations=[_base_configuration()],
        localities=[DummyLocality(), _locality_factory],
        feature_configurations=[[_feature_configuration()]],
        ks=ks,
        statistics=["mean"],
        **kwargs,  # type: ignore[arg-type]
    )


def test_validation_suite_shares_an_integer_seed_across_configurations() -> None:
    suite = _suite([2, 3], rng=11)

    assert {configuration.rng for configuration in suite} == {11}
    assert all(configuration.shuffle for configuration in suite)


def test_validation_suite_draws_one_fold_seed_from_a_generator() -> None:
    expected = RandomGenerator(4).derive_seed()

    suite = _suite([2], rng=RandomGenerator(4))

    assert {configuration.rng for configuration in suite} == {expected}


def test_validation_suite_draws_fold_seed_from_default_generator() -> None:
    set_seed(8)
    first = {configuration.rng for configuration in _suite([2])}
    set_seed(8)
    second = {configuration.rng for configuration in _suite([2])}
    set_seed(42)

    assert first == second
    assert len(first) == 1
    assert isinstance(next(iter(first)), int)


def test_validation_suite_needs_no_seed_without_shuffled_folds() -> None:
    assert {configuration.rng for configuration in _suite([-1])} == {None}
    assert {configuration.rng for configuration in _suite([2], shuffle=False)} == {None}


def test_validation_suite_rejects_invalid_rng() -> None:
    with pytest.raises(TypeError, match="rng"):
        _suite([2], rng="seed")
