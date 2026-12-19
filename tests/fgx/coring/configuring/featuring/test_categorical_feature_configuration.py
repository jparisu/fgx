from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration

# ---------------------------------------------------------------------------
# constructor, smoothing and n_categories
# ---------------------------------------------------------------------------


def test_constructor_default_smoothing_is_one_tenth() -> None:
    configuration = CategoricalFeatureConfiguration("color", np.array(["red", "blue"]))

    assert configuration.smoothing == 0.1
    assert configuration.n_categories == 2


def test_constructor_accepts_the_uniform_smoothing_upper_bound() -> None:
    configuration = CategoricalFeatureConfiguration(
        "island", np.array(["A", "B", "C"]), smoothing=2.0 / 3.0
    )

    assert configuration.smoothing == pytest.approx(2.0 / 3.0)
    assert configuration.n_categories == 3


def test_constructor_accepts_numerically_encoded_categories() -> None:
    configuration = CategoricalFeatureConfiguration("code", np.array([0, 1, 2]), smoothing=0.0)

    assert configuration.smoothing == 0.0
    assert configuration.feature_values.tolist() == [0, 1, 2]


def test_single_category_accepts_any_smoothing_in_unit_interval_edge_case() -> None:
    configuration = CategoricalFeatureConfiguration("flag", np.array(["yes"]), smoothing=0.5)

    assert configuration.smoothing == 0.5
    assert configuration.n_categories == 1


@pytest.mark.parametrize("smoothing", [-0.1, 0.7, np.nan, np.inf])
def test_constructor_rejects_out_of_range_smoothing(smoothing: float) -> None:
    with pytest.raises(ValueError, match="smoothing"):
        CategoricalFeatureConfiguration("island", np.array(["A", "B", "C"]), smoothing=smoothing)


@pytest.mark.parametrize("smoothing", [True, "0.1", None])
def test_constructor_rejects_non_real_smoothing(smoothing: object) -> None:
    with pytest.raises(TypeError, match="smoothing"):
        CategoricalFeatureConfiguration(
            "island",
            np.array(["A", "B"]),
            smoothing=smoothing,  # type: ignore[arg-type]
        )


def test_constructor_rejects_duplicated_categories() -> None:
    with pytest.raises(ValueError, match="unique"):
        CategoricalFeatureConfiguration("color", np.array(["red", "red"]))


def test_constructor_rejects_missing_categories() -> None:
    with pytest.raises(ValueError, match="missing"):
        CategoricalFeatureConfiguration("color", np.array(["red", None], dtype=object))


# ---------------------------------------------------------------------------
# encode
# ---------------------------------------------------------------------------


def test_encode_returns_category_positions() -> None:
    configuration = CategoricalFeatureConfiguration("color", np.array(["blue", "red"]))

    codes = configuration.encode(np.array(["red", "blue", "red"]))

    np.testing.assert_array_equal(codes, np.array([1.0, 0.0, 1.0]))


def test_encode_supports_categorical_series_and_numeric_categories() -> None:
    letters = CategoricalFeatureConfiguration("letter", np.array(["a", "b"]))
    numbers = CategoricalFeatureConfiguration("number", np.array([0.0, 1.0, 2.0]))

    letter_codes = letters.encode(pd.Series(pd.Categorical(["b", "a"])))
    number_codes = numbers.encode(np.array([2, 0]))

    np.testing.assert_array_equal(letter_codes, np.array([1.0, 0.0]))
    np.testing.assert_array_equal(number_codes, np.array([2.0, 0.0]))


def test_encode_unknown_and_missing_values_get_minus_one_edge_case() -> None:
    configuration = CategoricalFeatureConfiguration("color", np.array(["blue", "red"]))

    codes = configuration.encode(np.array(["green", None, "red"], dtype=object))

    np.testing.assert_array_equal(codes, np.array([-1.0, -1.0, 1.0]))


def test_encode_scalar_returns_one_code_edge_case() -> None:
    configuration = CategoricalFeatureConfiguration("color", np.array(["blue", "red"]))

    assert configuration.encode("red").tolist() == [1.0]  # type: ignore[arg-type]


def test_encode_rejects_multidimensional_values() -> None:
    configuration = CategoricalFeatureConfiguration("color", np.array(["blue", "red"]))

    with pytest.raises(ValueError, match="one-dimensional"):
        configuration.encode(pd.DataFrame({"a": ["red"], "b": ["blue"]}))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# from_default
# ---------------------------------------------------------------------------


def test_from_default_returns_sorted_unique_categories() -> None:
    dataset = pd.DataFrame({"color": ["red", "blue", "red", "green", "blue"]})

    configuration = CategoricalFeatureConfiguration.from_default(dataset, "color")

    assert configuration.study_feature == "color"
    assert configuration.feature_values.tolist() == ["blue", "green", "red"]
    assert configuration.smoothing == 0.1


def test_from_default_supports_numeric_codes_and_category_dtype() -> None:
    codes = pd.DataFrame({"island": [2.0, 0.0, 1.0, 0.0]})
    categories = pd.DataFrame({"island": pd.Categorical(["Dream", "Biscoe", "Dream"])})

    numeric = CategoricalFeatureConfiguration.from_default(codes, "island", smoothing=0.0)
    categorical = CategoricalFeatureConfiguration.from_default(categories, "island")

    assert numeric.feature_values.tolist() == [0.0, 1.0, 2.0]
    assert numeric.smoothing == 0.0
    assert categorical.feature_values.tolist() == ["Biscoe", "Dream"]


def test_from_default_preserves_single_unique_value_edge_case() -> None:
    dataset = pd.DataFrame({"flag": ["yes", "yes", "yes"]})

    configuration = CategoricalFeatureConfiguration.from_default(dataset, "flag")

    np.testing.assert_array_equal(configuration.feature_values, np.array(["yes"], dtype=object))


def test_from_default_keeps_first_appearance_for_unsortable_values_edge_case() -> None:
    dataset = pd.DataFrame({"mixed": pd.Series(["b", 1, "a"], dtype=object)})

    configuration = CategoricalFeatureConfiguration.from_default(dataset, "mixed")

    assert configuration.feature_values.tolist() == ["b", 1, "a"]


def test_from_default_rejects_missing_feature() -> None:
    dataset = pd.DataFrame({"color": ["red", "blue"]})

    with pytest.raises(ValueError, match="missing"):
        CategoricalFeatureConfiguration.from_default(dataset, "missing")


def test_from_default_rejects_nan_values() -> None:
    dataset = pd.DataFrame({"color": ["red", np.nan, "blue"]})

    with pytest.raises(ValueError, match="NaN"):
        CategoricalFeatureConfiguration.from_default(dataset, "color")


def test_from_default_rejects_out_of_range_smoothing() -> None:
    dataset = pd.DataFrame({"color": ["red", "blue"]})

    with pytest.raises(ValueError, match="smoothing"):
        CategoricalFeatureConfiguration.from_default(dataset, "color", smoothing=0.6)


# ---------------------------------------------------------------------------
# non-string column labels, such as DataFrame(array)
# ---------------------------------------------------------------------------


def _integer_labelled_frame() -> pd.DataFrame:
    return pd.DataFrame({0: [1.0, 2.0, 3.0], 1: ["b", "a", "b"]})


def test_from_default_finds_an_integer_column_by_its_string_name() -> None:
    configuration = CategoricalFeatureConfiguration.from_default(_integer_labelled_frame(), "1")

    assert configuration.study_feature == "1"
    assert configuration.feature_values.tolist() == ["a", "b"]


def test_from_default_accepts_the_integer_label_and_names_it_by_its_string() -> None:
    configuration = CategoricalFeatureConfiguration.from_default(
        _integer_labelled_frame(),
        1,  # type: ignore[arg-type]
        smoothing=0.0,
    )

    assert configuration.study_feature == "1"
    assert configuration.n_categories == 2


def test_from_default_prefers_an_exact_string_label_edge_case() -> None:
    dataset = pd.DataFrame({0: ["x", "y"], "0": ["p", "q"]})

    configuration = CategoricalFeatureConfiguration.from_default(dataset, "0")

    assert configuration.feature_values.tolist() == ["p", "q"]


@pytest.mark.parametrize(
    ("dataset", "feature", "match"),
    [
        (_integer_labelled_frame(), "2", "missing"),
        (pd.DataFrame([["a", "b"]], columns=["c", "c"]), "c", "more than one"),
    ],
)
def test_from_default_rejects_missing_or_duplicated_columns(
    dataset: pd.DataFrame, feature: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        CategoricalFeatureConfiguration.from_default(dataset, feature)
