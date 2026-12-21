from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

# ---------------------------------------------------------------------------
# constructor
# ---------------------------------------------------------------------------


def test_constructor_stores_the_values() -> None:
    configuration = NumericalFeatureConfiguration("age", np.array([1.0, 2.0]))

    np.testing.assert_array_equal(configuration.feature_values, np.array([1.0, 2.0]))
    assert configuration.study_feature == "age"


def test_constructor_keeps_integer_values_dtype_edge_case() -> None:
    configuration = NumericalFeatureConfiguration("month", np.array([1, 2, 3]))

    assert np.issubdtype(configuration.feature_values.dtype, np.integer)


def test_constructor_converts_numeric_object_arrays() -> None:
    configuration = NumericalFeatureConfiguration("x", np.array([1.0, 2.0], dtype=object))

    assert configuration.feature_values.dtype == float


@pytest.mark.parametrize(
    "values",
    [
        np.array(["a", "b"]),
        np.array([True, False]),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([1 + 1j]),
        np.array(["a", 1.0], dtype=object),
    ],
)
def test_constructor_rejects_non_real_or_non_finite_values(values: np.ndarray) -> None:
    with pytest.raises(ValueError):
        NumericalFeatureConfiguration("x", values)


# ---------------------------------------------------------------------------
# from_default
# ---------------------------------------------------------------------------


def test_from_default_is_a_100_point_linspace_over_the_observed_range() -> None:
    dataset = pd.DataFrame({"age": [10.0, 20.0, 35.0, 40.0, 50.0]})

    configuration = NumericalFeatureConfiguration.from_default(dataset, "age")

    assert configuration.study_feature == "age"
    np.testing.assert_allclose(configuration.feature_values, np.linspace(10.0, 50.0, 100))


def test_from_default_with_n_points() -> None:
    dataset = pd.DataFrame({"month": [1, 4, 7, 12]})

    configuration = NumericalFeatureConfiguration.from_default(dataset, "month", n_points=12)

    np.testing.assert_allclose(configuration.feature_values, np.arange(1.0, 13.0))


def test_from_default_constant_column_yields_its_single_value_edge_case() -> None:
    dataset = pd.DataFrame({"age": [3.0, 3.0, 3.0]})

    configuration = NumericalFeatureConfiguration.from_default(dataset, "age")

    np.testing.assert_array_equal(configuration.feature_values, np.array([3.0]))


def test_from_default_accepts_integer_and_boolean_columns() -> None:
    dataset = pd.DataFrame({"year": [0, 1, 1], "flag": [True, False, True]})

    year = NumericalFeatureConfiguration.from_default(dataset, "year", n_points=2)
    flag = NumericalFeatureConfiguration.from_default(dataset, "flag", n_points=2)

    np.testing.assert_array_equal(year.feature_values, np.array([0.0, 1.0]))
    np.testing.assert_array_equal(flag.feature_values, np.array([0.0, 1.0]))


def test_from_default_with_explicit_n_bins_matches_requested_count() -> None:
    dataset = pd.DataFrame({"age": [0.0, 2.0, 4.0, 6.0, 8.0]})

    configuration = NumericalFeatureConfiguration.from_default(dataset, "age", n_bins=4)

    assert configuration.feature_values.size == 4
    np.testing.assert_allclose(configuration.feature_values, np.array([1.0, 3.0, 5.0, 7.0]))


def test_from_default_rejects_missing_feature() -> None:
    dataset = pd.DataFrame({"age": [10.0, 20.0, 30.0]})

    with pytest.raises(ValueError, match="missing"):
        NumericalFeatureConfiguration.from_default(dataset, "missing")


def test_from_default_rejects_nan_values() -> None:
    dataset = pd.DataFrame({"age": [10.0, np.nan, 30.0]})

    with pytest.raises(ValueError, match="NaN"):
        NumericalFeatureConfiguration.from_default(dataset, "age")


def test_from_default_rejects_non_numeric_column() -> None:
    dataset = pd.DataFrame({"city": ["A", "B"]})

    with pytest.raises(ValueError, match="CategoricalFeatureConfiguration"):
        NumericalFeatureConfiguration.from_default(dataset, "city")


def test_from_default_rejects_both_grid_options() -> None:
    dataset = pd.DataFrame({"age": [0.0, 1.0, 2.0]})

    with pytest.raises(ValueError, match="at most one"):
        NumericalFeatureConfiguration.from_default(dataset, "age", n_points=10, n_bins=3)


def test_from_default_rejects_too_few_points() -> None:
    dataset = pd.DataFrame({"age": [0.0, 1.0]})

    with pytest.raises(ValueError, match="at least 2"):
        NumericalFeatureConfiguration.from_default(dataset, "age", n_points=1)


@pytest.mark.parametrize("n_points", [True, 2.5])
def test_from_default_rejects_non_integer_points(n_points: object) -> None:
    dataset = pd.DataFrame({"age": [0.0, 1.0]})

    with pytest.raises(TypeError, match="integer"):
        NumericalFeatureConfiguration.from_default(dataset, "age", n_points=n_points)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# non-string column labels, such as DataFrame(array)
# ---------------------------------------------------------------------------


def _integer_labelled_frame() -> pd.DataFrame:
    return pd.DataFrame(np.column_stack([np.linspace(0.0, 4.0, 5), np.arange(5.0) * 10.0]))


def test_from_default_finds_an_integer_column_by_its_string_name() -> None:
    configuration = NumericalFeatureConfiguration.from_default(
        _integer_labelled_frame(), "1", n_points=3
    )

    assert configuration.study_feature == "1"
    np.testing.assert_allclose(configuration.feature_values, [0.0, 20.0, 40.0])


def test_from_default_accepts_the_integer_label_and_names_it_by_its_string() -> None:
    dataset = _integer_labelled_frame()
    configuration = NumericalFeatureConfiguration.from_default(dataset, 0, n_bins=2)  # type: ignore[arg-type]
    base = RegressionBaseConfiguration(model=lambda frame: frame[0].to_numpy(), dataset=dataset)

    assert configuration.study_feature == "0"
    np.testing.assert_allclose(configuration.feature_values, [1.0, 3.0])
    assert ExplanationConfiguration(base, [configuration]).features_to_study() == ["0"]


@pytest.mark.parametrize(
    ("dataset", "feature", "match"),
    [
        (_integer_labelled_frame(), "2", "missing"),
        (pd.DataFrame([[1.0, 2.0]], columns=["x", "x"]), "x", "more than one"),
    ],
)
def test_from_default_rejects_missing_or_duplicated_columns(
    dataset: pd.DataFrame, feature: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        NumericalFeatureConfiguration.from_default(dataset, feature)
