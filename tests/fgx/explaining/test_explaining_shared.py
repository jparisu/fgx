"""Unit tests for the package-private helpers of fgx.explaining."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.explaining import _shared
from fgx.mathing.localiting import UniformLocality
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality


def test_validate_choice() -> None:
    assert _shared.validate_choice("mode", "std", ("std", "minmax")) == "std"
    assert _shared.validate_choice("mode", "minmax", ("std", "minmax")) == "minmax"
    with pytest.raises(ValueError, match="'std', 'minmax'"):
        _shared.validate_choice("mode", "STD", ("std", "minmax"))
    with pytest.raises(ValueError, match="mode"):
        _shared.validate_choice("mode", 1, ("std",))


@pytest.mark.parametrize("size", [2, 100, np.int64(30)])
def test_validate_grid_size_accepts_integers(size: int) -> None:
    assert _shared.validate_grid_size(size) == int(size)


def test_validate_grid_size_keeps_none_for_the_default_edge_case() -> None:
    assert _shared.validate_grid_size(None) is None


@pytest.mark.parametrize(("size", "error"), [(1, ValueError), (2.0, TypeError), (False, TypeError)])
def test_validate_grid_size_rejects(size: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="grid_size"):
        _shared.validate_grid_size(size)


def test_resolve_cyclic_features() -> None:
    assert _shared.resolve_cyclic_features(None) == {}
    assert _shared.resolve_cyclic_features({"mnth": 12, "hour": 24.0}) == {
        "mnth": 12.0,
        "hour": 24.0,
    }
    with pytest.raises(ValueError, match="positive"):
        _shared.resolve_cyclic_features({"mnth": float("inf")})
    with pytest.raises(TypeError, match="real number"):
        _shared.resolve_cyclic_features({"mnth": True})


def test_resolve_categorical_smoothing() -> None:
    assert _shared.resolve_categorical_smoothing(None) == (None, {})
    assert _shared.resolve_categorical_smoothing(0.25) == (0.25, {})
    assert _shared.resolve_categorical_smoothing({"island": 0}) == (None, {"island": 0.0})
    assert _shared.resolve_categorical_smoothing(1) == (1.0, {})  # gamma = 1 accepts 1
    with pytest.raises(ValueError, match="categorical_smoothing"):
        _shared.resolve_categorical_smoothing(float("nan"))
    with pytest.raises(TypeError, match="categorical_smoothing"):
        _shared.resolve_categorical_smoothing("0.1")  # type: ignore[arg-type]


def test_resolve_localities_splits_shared_and_per_feature() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(1.0))
    flat = UniformLocality()
    shared, per_feature = _shared.resolve_localities({"kernel": kernel, "x2": {"uniform": flat}})
    assert shared == {"kernel": kernel}
    assert per_feature == {"x2": {"uniform": flat}}
    assert _shared.resolve_localities(None) == ({}, {})


@pytest.mark.parametrize(
    ("localities", "error"),
    [
        ([("kernel", UniformLocality())], TypeError),
        ({1: UniformLocality()}, TypeError),
        ({"x": {1: UniformLocality()}}, TypeError),
        ({"m": MarginalLocality([np.arange(3.0), np.arange(3.0)])}, ValueError),
    ],
)
def test_resolve_localities_rejects(localities: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="localities"):
        _shared.resolve_localities(localities)  # type: ignore[arg-type]


def test_class_key_and_selector_validation() -> None:
    keys = ["a", "b", "c"]
    assert _shared.class_key(keys, None) == "a"
    assert _shared.class_key(keys, "b") == "b"
    assert _shared.class_key(keys, -1) == "c"
    assert _shared.class_key(keys, np.int64(1)) == "b"
    _shared.validate_class_selector(None, keys)
    with pytest.raises(ValueError, match="class_selector"):
        _shared.class_key(keys, "d")
    with pytest.raises(ValueError, match="class_selector"):
        _shared.class_key(keys, 3)
    with pytest.raises(TypeError, match="class_selector"):
        _shared.validate_class_selector(True, keys)


@pytest.mark.parametrize(
    ("column", "categorical"),
    [
        (pd.Series(["a", "b"]), True),
        (pd.Series(["a", "b"], dtype="category"), True),
        (pd.Series([1, 2], dtype="category"), True),
        (pd.Series([True, False]), True),
        (pd.Series([1.0, 2.0]), False),
        (pd.Series([1, 2]), False),
    ],
)
def test_is_categorical_column(column: pd.Series, categorical: bool) -> None:
    assert _shared.is_categorical_column(column) is categorical


def test_category_positions() -> None:
    np.testing.assert_array_equal(
        _shared.category_positions(["b", "a", "b"], ["a", "b"]), [1.0, 0.0, 1.0]
    )
    np.testing.assert_array_equal(_shared.category_positions([2, 1.0], [1.0, 2.0]), [1.0, 0.0])
    positions = _shared.category_positions(["a", "z"], ["a"])
    assert positions[0] == 0.0 and np.isnan(positions[1])
    assert _shared.category_positions([], ["a"]).size == 0


@pytest.mark.parametrize(
    ("value", "label"), [(2.0, "2"), (2.5, "2.5"), ("Dream", "Dream"), (np.int64(3), "3")]
)
def test_category_label(value: object, label: str) -> None:
    assert _shared.category_label(value) == label


def test_bar_edges() -> None:
    assert _shared.bar_edges(1, 0.8) == pytest.approx([-0.4, 0.4])
    assert _shared.bar_edges(2, 1.0) == pytest.approx([-0.5, 0.5, 0.5, 1.5])
    assert _shared.bar_edges(0, 0.8) == pytest.approx([-0.4])


def _context(features: list[str] | None = None) -> ExplanationContext:
    dataset = pd.DataFrame({"x": np.linspace(0.0, 1.0, 12), "g": ["a", "b", "c"] * 4})
    base = RegressionBaseConfiguration(
        model=lambda frame: frame["x"].to_numpy(float), dataset=dataset
    )
    configurations = [
        CategoricalFeatureConfiguration.from_default(dataset, feature)
        if feature == "g"
        else NumericalFeatureConfiguration.from_default(dataset, feature, grid_size=5)
        for feature in features or []
    ]
    return ExplanationContext(ExplanationConfiguration(base, configurations))


@pytest.mark.parametrize(
    ("features", "names"),
    [
        ("x1", ["x1"]),
        (["x1", "x2"], ["x1", "x2"]),
        (0, ["0"]),
        ([0, np.int64(1), "x"], ["0", "1", "x"]),
    ],
)
def test_normalize_features(features: object, names: list[str]) -> None:
    assert _shared.normalize_features(features) == names


def test_normalize_features_allows_no_feature_edge_case() -> None:
    assert _shared.normalize_features(None, allow_empty=True) == []
    assert _shared.normalize_features([], allow_empty=True) == []


@pytest.mark.parametrize("features", [[], (), None])
def test_normalize_features_rejects_no_feature(features: object) -> None:
    with pytest.raises(ValueError, match="give at least one feature"):
        _shared.normalize_features(features)


def test_feature_column_finds_string_and_integer_labels() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0], 0: [3.0, 4.0]})
    assert _shared.feature_column(frame, "x").tolist() == [1.0, 2.0]
    assert _shared.feature_column(frame, "0").tolist() == [3.0, 4.0]


def test_feature_column_prefers_an_exact_label_edge_case() -> None:
    frame = pd.DataFrame({0: [1.0], "0": [2.0]})
    assert _shared.feature_column(frame, "0").tolist() == [2.0]


def test_feature_column_rejects_missing_and_duplicated_columns() -> None:
    with pytest.raises(KeyError):
        _shared.feature_column(pd.DataFrame({"x": [1.0]}), "y")
    with pytest.raises(ValueError, match="more than one"):
        _shared.feature_column(pd.DataFrame([[1.0, 2.0]], columns=["x", "x"]), "x")


def test_dataframe_of() -> None:
    context = _context()
    base = context.configuration.base_configuration
    assert _shared.dataframe_of(base) is base.dataset
    array_base = RegressionBaseConfiguration(model=lambda x: x, dataset=np.arange(3.0))
    frame = _shared.dataframe_of(array_base)
    assert list(frame.columns) == ["feature_0"] and frame.shape == (3, 1)


def test_build_feature_configuration() -> None:
    frame = _context().configuration.reference_dataframe()
    numerical = _shared.build_feature_configuration(frame, "x", False, grid_size=4)
    assert isinstance(numerical, NumericalFeatureConfiguration)
    assert len(numerical.feature_values) == 4
    categorical = _shared.build_feature_configuration(frame, "g", True)
    assert isinstance(categorical, CategoricalFeatureConfiguration)
    default = _shared.build_feature_configuration(frame, "x", False)
    assert len(default.feature_values) == 100
    with pytest.raises(ValueError, match="not numeric"):
        _shared.build_feature_configuration(frame, "g", False)


def test_finite_max() -> None:
    assert _shared.finite_max([1.0, np.nan, 3.0]) == 3.0
    assert _shared.finite_max(np.array([[2.0], [-np.inf]])) == 2.0
    assert _shared.finite_max([np.nan]) == 0.0
    with pytest.raises(ValueError):
        _shared.finite_max(["a"])


@pytest.mark.parametrize("factor", [1, 0.25, 4.0])
def test_validate_bandwidth_factor_returns_a_float(factor: float) -> None:
    value = _shared.validate_bandwidth_factor(factor)
    assert value == float(factor)
    assert isinstance(value, float)


def test_validate_bandwidth_factor_accepts_numpy_numbers_edge_case() -> None:
    assert _shared.validate_bandwidth_factor(np.float32(0.5)) == 0.5


@pytest.mark.parametrize(
    ("factor", "error"),
    [
        (0.0, ValueError),
        (-2.0, ValueError),
        (np.nan, ValueError),
        (True, TypeError),
        ("1", TypeError),
    ],
)
def test_validate_bandwidth_factor_rejects_invalid_values(
    factor: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="bandwidth_factor"):
        _shared.validate_bandwidth_factor(factor)


# ---------------------------------------------------------------------------
# What a context studies
# ---------------------------------------------------------------------------


def _classifier_context() -> ExplanationContext:
    from fgx.coring.configuring.basing import ClassificationBaseConfiguration

    dataset = pd.DataFrame({"x": np.linspace(0.0, 1.0, 12)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        values = frame["x"].to_numpy(float)
        return np.column_stack([values, 1.0 - values])

    base = ClassificationBaseConfiguration(model=model, dataset=dataset, class_names=["yes", "no"])
    configuration = NumericalFeatureConfiguration.from_default(dataset, "x", grid_size=4)
    return ExplanationContext(ExplanationConfiguration(base, [configuration]))


def test_study_feature_kind_and_configuration_of_a_numerical_context() -> None:
    context = _context(["x"])
    assert _shared.study_feature(context) == "x"
    assert _shared.feature_kind(context) is _shared.FeatureKind.NUMERICAL
    assert len(_shared.feature_configuration(context).feature_values) == 5
    assert _shared.category_ticks(context) is None


def test_categories_and_ticks_of_a_categorical_context() -> None:
    context = _context(["g"])
    assert _shared.feature_kind(context) is _shared.FeatureKind.CATEGORICAL
    assert _shared.categories(context) == ["a", "b", "c"]
    assert _shared.category_ticks(context) == {0.0: "a", 1.0: "b", 2.0: "c"}


def test_study_feature_needs_one_feature_and_a_context() -> None:
    with pytest.raises(ValueError, match="exactly one feature"):
        _shared.study_feature(_context(["x", "g"]))
    with pytest.raises(TypeError, match="ExplanationContext"):
        _shared.study_feature("x")  # type: ignore[arg-type]


def test_class_names_and_base_dataframe() -> None:
    assert _shared.class_names(_context(["x"])) == []
    assert _shared.class_names(_classifier_context()) == ["yes", "no"]
    assert list(_shared.base_dataframe(_context(["x"])).columns) == ["x", "g"]


def test_default_context_studies_one_feature_with_the_default_localities() -> None:
    base = _context(["x"]).configuration.base_configuration
    context = _shared.default_context(base, "x", grid_size=7)
    assert _shared.study_feature(context) == "x"
    assert len(_shared.feature_configuration(context).feature_values) == 7
    assert set(context.configuration.locality_configurations) == {"uniform", "marginal", "kernel"}


def test_default_context_reads_text_columns_as_categories_and_adds_localities() -> None:
    base = _context(["g"]).configuration.base_configuration
    context = _shared.default_context(base, "g", localities={"flat": UniformLocality()})
    assert _shared.feature_kind(context) is _shared.FeatureKind.CATEGORICAL
    assert "flat" in context.configuration.locality_configurations


def test_default_context_rejects_a_missing_or_cyclic_categorical_feature() -> None:
    base = _context(["x"]).configuration.base_configuration
    with pytest.raises(ValueError, match="not in the dataset"):
        _shared.default_context(base, "missing")
    with pytest.raises(ValueError, match="cyclic"):
        _shared.default_context(base, "g", period=3.0)


def test_default_context_warns_that_dates_are_studied_as_categories() -> None:
    data = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=4), "y": np.arange(4.0)})
    base = RegressionBaseConfiguration(lambda X: X["y"].to_numpy(), data)

    with pytest.warns(UserWarning, match="'day' holds dates, so it is studied as 4 categories"):
        context = _shared.default_context(base, "day")

    assert _shared.feature_kind(context).name == "CATEGORICAL"


def test_default_context_does_not_warn_about_dates_declared_categorical_edge_case() -> None:
    data = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=4), "y": np.arange(4.0)})
    base = RegressionBaseConfiguration(lambda X: X["y"].to_numpy(), data)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _shared.default_context(base, "day", categorical=True)
