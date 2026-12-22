from __future__ import annotations

from abc import ABC

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.featuring import FeatureConfiguration


class ConcreteFeatureConfiguration(FeatureConfiguration):
    @classmethod
    def from_default(cls, *args: object, **kwargs: object) -> ConcreteFeatureConfiguration:
        return cls(study_feature="feature", feature_values=np.array([1.0, 2.0]))


def test_feature_configuration_is_abstract_base_class() -> None:
    assert issubclass(FeatureConfiguration, ABC)


# ---------------------------------------------------------------------------
# constructor and properties
# ---------------------------------------------------------------------------


def test_constructor_stores_study_feature_and_values() -> None:
    configuration = ConcreteFeatureConfiguration(
        study_feature="income",
        feature_values=np.array([10.0, 20.0, 30.0]),
    )

    assert configuration.study_feature == "income"
    np.testing.assert_array_equal(configuration.feature_values, np.array([10.0, 20.0, 30.0]))


def test_constructor_copies_values_so_later_mutation_has_no_effect() -> None:
    values = np.array([1.0, 2.0, 3.0])
    configuration = ConcreteFeatureConfiguration("x", values)

    values[0] = 100.0

    np.testing.assert_array_equal(configuration.feature_values, np.array([1.0, 2.0, 3.0]))


def test_constructor_accepts_a_list_of_strings() -> None:
    configuration = ConcreteFeatureConfiguration("city", ["A", "B"])  # type: ignore[arg-type]

    assert configuration.feature_values.tolist() == ["A", "B"]


def test_feature_values_are_read_only() -> None:
    configuration = ConcreteFeatureConfiguration("x", np.array([1.0, 2.0]))

    with pytest.raises(ValueError):
        configuration.feature_values[0] = 5.0


def test_properties_cannot_be_reassigned() -> None:
    configuration = ConcreteFeatureConfiguration("x", np.array([1.0, 2.0]))

    with pytest.raises(AttributeError):
        configuration.study_feature = "y"  # type: ignore[misc]


def test_single_value_edge_case() -> None:
    configuration = ConcreteFeatureConfiguration("x", np.array([7.0]))

    assert configuration.feature_values.shape == (1,)


@pytest.mark.parametrize(
    ("feature", "values", "message"),
    [
        ("", np.array([1.0]), "empty"),
        ("x", np.array([[1.0, 2.0]]), "one-dimensional"),
        ("x", np.array([]), "empty"),
    ],
)
def test_constructor_rejects_invalid_inputs(feature: str, values: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ConcreteFeatureConfiguration(feature, values)


# ---------------------------------------------------------------------------
# encode
# ---------------------------------------------------------------------------


def test_encode_reads_values_as_floats() -> None:
    configuration = ConcreteFeatureConfiguration("x", np.array([1.0]))

    encoded = configuration.encode(np.array([1, 2, 3]))

    assert encoded.dtype == float
    np.testing.assert_array_equal(encoded, np.array([1.0, 2.0, 3.0]))


def test_encode_accepts_a_pandas_series() -> None:
    configuration = ConcreteFeatureConfiguration("x", np.array([1.0]))

    encoded = configuration.encode(pd.Series([0.5, 1.5]))

    np.testing.assert_array_equal(encoded, np.array([0.5, 1.5]))


def test_encode_scalar_returns_one_value_edge_case() -> None:
    configuration = ConcreteFeatureConfiguration("x", np.array([1.0]))

    assert configuration.encode(4.0).tolist() == [4.0]  # type: ignore[arg-type]


def test_encode_rejects_non_numeric_values() -> None:
    configuration = ConcreteFeatureConfiguration("x", np.array([1.0]))

    with pytest.raises(ValueError, match="numeric"):
        configuration.encode(np.array(["a", "b"]))


def test_encode_rejects_multidimensional_values() -> None:
    configuration = ConcreteFeatureConfiguration("x", np.array([1.0]))

    with pytest.raises(ValueError, match="one-dimensional"):
        configuration.encode(np.ones((2, 2)))
