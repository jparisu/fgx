from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting.marginalizing import MarginalLocality

# ---------------------------------------------------------------------------
# constructor and period
# ---------------------------------------------------------------------------


def test_constructor_stores_values_and_default_linear_period() -> None:
    configuration = NumericalFeatureConfiguration("age", np.array([1.0, 2.0]))

    np.testing.assert_array_equal(configuration.feature_values, np.array([1.0, 2.0]))
    assert configuration.period is None


def test_constructor_stores_a_cyclic_period() -> None:
    configuration = NumericalFeatureConfiguration("month", np.arange(1, 13), period=12)

    assert configuration.period == 12.0
    assert isinstance(configuration.period, float)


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


@pytest.mark.parametrize("period", [0.0, -1.0, np.inf, np.nan])
def test_constructor_rejects_non_positive_or_non_finite_period(period: float) -> None:
    with pytest.raises(ValueError, match="period"):
        NumericalFeatureConfiguration("x", np.array([1.0]), period=period)


@pytest.mark.parametrize("period", [True, "12"])
def test_constructor_rejects_non_real_period(period: object) -> None:
    with pytest.raises(TypeError, match="period"):
        NumericalFeatureConfiguration("x", np.array([1.0]), period=period)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# from_default
# ---------------------------------------------------------------------------


def test_from_default_is_a_100_point_linspace_over_the_observed_range() -> None:
    dataset = pd.DataFrame({"age": [10.0, 20.0, 35.0, 40.0, 50.0]})

    configuration = NumericalFeatureConfiguration.from_default(dataset, "age")

    assert configuration.study_feature == "age"
    np.testing.assert_allclose(configuration.feature_values, np.linspace(10.0, 50.0, 100))
    assert configuration.period is None


def test_from_default_with_n_points_and_period() -> None:
    dataset = pd.DataFrame({"month": [1, 4, 7, 12]})

    configuration = NumericalFeatureConfiguration.from_default(
        dataset, "month", n_points=12, period=12
    )

    np.testing.assert_allclose(configuration.feature_values, np.arange(1.0, 13.0))
    assert configuration.period == 12.0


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


def test_from_default_with_locality_uses_feature_specific_bin_midpoints() -> None:
    dataset = pd.DataFrame(
        {
            "age": [0.0, 2.0, 4.0, 6.0],
            "income": [10.0, 20.0, 30.0, 40.0],
        }
    )
    locality = MarginalLocality.from_nbins(dataset.to_numpy(), bins_per_dim=np.array([3, 2]))

    configuration = NumericalFeatureConfiguration.from_default(
        dataset,
        "age",
        locality=locality,
    )

    np.testing.assert_allclose(configuration.feature_values, np.array([1.0, 3.0, 5.0]))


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


@pytest.mark.parametrize(
    "options",
    [
        {"n_points": 10, "n_bins": 3},
        {"n_points": 10, "locality": "placeholder"},
        {"n_bins": 3, "locality": "placeholder"},
    ],
)
def test_from_default_rejects_more_than_one_grid_option(options: dict[str, object]) -> None:
    dataset = pd.DataFrame({"age": [0.0, 1.0, 2.0]})
    if options.get("locality") == "placeholder":
        options["locality"] = MarginalLocality.from_bins(dataset.to_numpy(), n_bins=2)

    with pytest.raises(ValueError, match="at most one"):
        NumericalFeatureConfiguration.from_default(dataset, "age", **options)  # type: ignore[arg-type]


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
# kernel and bandwidth_factor
# ---------------------------------------------------------------------------


def test_kernel_options_default_to_the_paper_gaussian() -> None:
    configuration = NumericalFeatureConfiguration("x", np.array([1.0, 2.0]))

    assert configuration.kernel == "gaussian"
    assert configuration.bandwidth_factor == 1.0
    assert NumericalFeatureConfiguration.KERNELS == (
        "gaussian",
        "epanechnikov",
        "triangular",
        "uniform",
    )


@pytest.mark.parametrize("kernel", ["gaussian", "epanechnikov", "triangular", "uniform"])
def test_kernel_options_are_stored(kernel: str) -> None:
    configuration = NumericalFeatureConfiguration(
        "x", np.array([1.0]), kernel=kernel, bandwidth_factor=2
    )

    assert configuration.kernel == kernel
    assert configuration.bandwidth_factor == 2.0
    assert isinstance(configuration.bandwidth_factor, float)


def test_from_default_passes_the_kernel_options() -> None:
    dataset = pd.DataFrame({"month": np.arange(1.0, 13.0)})

    configuration = NumericalFeatureConfiguration.from_default(
        dataset, "month", n_points=4, period=12, kernel="triangular", bandwidth_factor=0.5
    )

    assert configuration.kernel == "triangular"
    assert configuration.bandwidth_factor == 0.5
    assert configuration.period == 12.0


def test_bandwidth_factor_accepts_a_tiny_positive_value_edge_case() -> None:
    configuration = NumericalFeatureConfiguration("x", np.array([1.0]), bandwidth_factor=1e-9)

    assert configuration.bandwidth_factor == 1e-9


@pytest.mark.parametrize(("kernel", "error"), [("cosine", ValueError), (None, TypeError)])
def test_constructor_rejects_unknown_kernels(kernel: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="kernel"):
        NumericalFeatureConfiguration("x", np.array([1.0]), kernel=kernel)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("factor", "error"),
    [
        (0.0, ValueError),
        (-1.0, ValueError),
        (np.inf, ValueError),
        (True, TypeError),
        ("2", TypeError),
    ],
)
def test_constructor_rejects_invalid_bandwidth_factors(
    factor: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="bandwidth_factor"):
        NumericalFeatureConfiguration("x", np.array([1.0]), bandwidth_factor=factor)  # type: ignore[arg-type]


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
    assert ConfigurationContext(base, [configuration]).features_to_study() == ["0"]


def test_from_default_reuses_locality_bins_of_an_integer_column_edge_case() -> None:
    dataset = _integer_labelled_frame()
    locality = MarginalLocality.from_nbins(dataset.to_numpy(), bins_per_dim=np.array([2, 4]))

    configuration = NumericalFeatureConfiguration.from_default(dataset, "1", locality=locality)

    np.testing.assert_allclose(configuration.feature_values, [5.0, 15.0, 25.0, 35.0])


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
