from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
from fgx.mathing.localiting import UniformLocality


def _base_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [10.0, 20.0],
            "income": [100.0, 200.0],
            "city": ["A", "B"],
        }
    )


def _base_configuration() -> RegressionBaseConfiguration:
    dataset = _base_dataset()
    return RegressionBaseConfiguration(
        model=lambda X: X["age"].to_numpy(dtype=float) + X["income"].to_numpy(dtype=float),
        dataset=dataset,
    )


def test_features_to_study_preserves_feature_configuration_order() -> None:
    context = ExplanationConfiguration(
        base_configuration=_base_configuration(),
        feature_configurations=[
            CategoricalFeatureConfiguration("city", np.array(["A", "B"], dtype=object)),
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
        ],
    )

    assert context.features_to_study() == ["city", "age"]


def test_non_study_features_are_complement_in_base_feature_order() -> None:
    context = ExplanationConfiguration(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("income", np.array([50.0, 75.0])),
            CategoricalFeatureConfiguration("city", np.array(["A"], dtype=object)),
        ],
    )

    assert context.non_study_features() == ["age"]


def test_virtual_dataframe_row_count_matches_grid_product_times_dataset_size() -> None:
    context = ExplanationConfiguration(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0, 7.0])),
        ],
    )

    virtual = context.virtual_dataframe()

    assert len(virtual) == 2 * 3 * len(_base_dataset())


def test_virtual_dataframe_preserves_non_study_feature_values_per_original_row() -> None:
    context = ExplanationConfiguration(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0])),
        ],
    )

    virtual = context.virtual_dataframe()
    original_city_values = _base_dataset()["city"].to_list()

    for start in range(0, len(virtual), len(original_city_values)):
        assert virtual.iloc[start : start + len(original_city_values)]["city"].to_list() == (
            original_city_values
        )


def test_get_grid_shape_matches_feature_value_lengths_plus_dataset_size() -> None:
    context = ExplanationConfiguration(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0, 7.0])),
        ],
    )

    grid = context.get_grid()

    assert grid.shape() == (2, 3, len(_base_dataset()))


def test_get_grid_axis_keys_match_features_plus_dataset_index_axis() -> None:
    context = ExplanationConfiguration(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            CategoricalFeatureConfiguration("city", np.array(["A", "B"], dtype=object)),
        ],
    )

    grid = context.get_grid()

    assert grid.keys() == ("age", "city", "dataset_index")


def test_get_grid_predictions_shape_aligns_with_grid_shape() -> None:
    context = ExplanationConfiguration(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0])),
        ],
    )

    predictions = context.get_grid_predictions()

    assert predictions.shape() == context.get_grid().shape()
    assert predictions[1, 1, 0] == {"target": 7.0}


def test_single_study_feature_edge_case() -> None:
    context = ExplanationConfiguration(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0, 2.0])),
        ],
    )

    assert context.features_to_study() == ["age"]
    assert context.get_grid().shape() == (3, len(_base_dataset()))


def test_all_dataset_features_as_study_features_edge_case() -> None:
    dataset = pd.DataFrame(
        {
            "age": [10.0, 20.0],
            "income": [100.0, 200.0],
        }
    )
    base_configuration = RegressionBaseConfiguration(
        model=lambda X: X["age"].to_numpy(dtype=float) + X["income"].to_numpy(dtype=float),
        dataset=dataset,
    )
    context = ExplanationConfiguration(
        base_configuration=base_configuration,
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0])),
        ],
    )

    assert context.non_study_features() == []
    assert list(context.virtual_dataframe().columns) == ["age", "income"]


def test_constructor_rejects_feature_not_present_in_base_configuration() -> None:
    with pytest.raises(ValueError, match="missing"):
        ExplanationConfiguration(
            base_configuration=_base_configuration(),
            feature_configurations=[
                NumericalFeatureConfiguration("missing", np.array([0.0, 1.0])),
            ],
        )


def test_constructor_rejects_duplicated_study_features() -> None:
    with pytest.raises(ValueError, match="more than once"):
        ExplanationConfiguration(
            base_configuration=_base_configuration(),
            feature_configurations=[
                NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
                NumericalFeatureConfiguration("age", np.array([2.0])),
            ],
        )


def test_constructor_rejects_non_feature_configuration_entries() -> None:
    with pytest.raises(TypeError, match="FeatureConfiguration"):
        ExplanationConfiguration(
            base_configuration=_base_configuration(),
            feature_configurations=["age"],  # type: ignore[list-item]
        )


def test_constructor_defaults_to_no_studied_feature() -> None:
    context = ExplanationConfiguration(_base_configuration())

    assert context.feature_configurations == []
    assert context.features_to_study() == []
    assert context.get_grid().keys() == ("dataset_index",)


def test_constructor_accepts_a_tuple_and_copies_it_into_a_list() -> None:
    configurations = (NumericalFeatureConfiguration("age", np.array([0.0])),)

    context = ExplanationConfiguration(_base_configuration(), configurations)

    assert context.feature_configurations == list(configurations)


# ---------------------------------------------------------------------------
# reference_dataframe
# ---------------------------------------------------------------------------


def test_reference_dataframe_returns_a_copy_of_a_dataframe_dataset() -> None:
    context = ExplanationConfiguration(_base_configuration())

    reference = context.reference_dataframe()
    reference.loc[0, "age"] = -1.0

    pd.testing.assert_frame_equal(context.reference_dataframe(), _base_dataset())


def test_reference_dataframe_names_numpy_columns() -> None:
    base = RegressionBaseConfiguration(model=lambda X: X[:, 0], dataset=np.array([[1.0, 2.0]]))

    reference = ExplanationConfiguration(base).reference_dataframe()

    assert list(reference.columns) == ["feature_0", "feature_1"]


def test_reference_dataframe_reshapes_a_one_dimensional_array_edge_case() -> None:
    base = RegressionBaseConfiguration(model=lambda X: X[:, 0], dataset=np.array([1.0, 2.0, 3.0]))

    reference = ExplanationConfiguration(base).reference_dataframe()

    assert reference.shape == (3, 1)
    assert list(reference.columns) == ["feature_0"]


def test_reference_dataframe_rejects_column_count_mismatch() -> None:
    base = RegressionBaseConfiguration(model=lambda X: X[:, 0], dataset=np.ones((2, 2, 2)))

    with pytest.raises(ValueError):
        ExplanationConfiguration(base).reference_dataframe()


# ---------------------------------------------------------------------------
# virtual_dataframe (vectorized and cached)
# ---------------------------------------------------------------------------


def test_virtual_dataframe_matches_the_product_expansion_reference() -> None:
    from itertools import product

    configurations = [
        NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
        CategoricalFeatureConfiguration("city", np.array(["X", "Y", "Z"], dtype=object)),
    ]
    context = ExplanationConfiguration(_base_configuration(), configurations)
    frames = []
    for age, city in product([0.0, 1.0], ["X", "Y", "Z"]):
        frame = _base_dataset()
        frame["age"] = age
        frame["city"] = city
        frames.append(frame)
    expected = pd.concat(frames, ignore_index=True)

    virtual = context.virtual_dataframe()

    assert virtual["age"].tolist() == expected["age"].tolist()
    assert virtual["city"].tolist() == expected["city"].tolist()
    assert virtual["income"].tolist() == expected["income"].tolist()


def test_virtual_dataframe_is_cached_and_returned_as_independent_copies() -> None:
    calls = 0
    context = ExplanationConfiguration(
        _base_configuration(), [NumericalFeatureConfiguration("age", np.array([0.0, 1.0]))]
    )
    original_build = context._build_virtual

    def counting_build() -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return original_build()

    context._build_virtual = counting_build  # type: ignore[method-assign]
    first = context.virtual_dataframe()
    first.loc[0, "age"] = 99.0
    second = context.virtual_dataframe()

    assert calls == 1
    assert second.loc[0, "age"] == 0.0


def test_virtual_dataframe_keeps_non_studied_string_columns_untouched() -> None:
    dataset = pd.DataFrame({"x": [1.0, 2.0], "label": pd.Series(["a", "b"], dtype="string")})
    base = RegressionBaseConfiguration(model=lambda X: X["x"].to_numpy(float), dataset=dataset)
    context = ExplanationConfiguration(base, [NumericalFeatureConfiguration("x", np.array([5.0]))])

    virtual = context.virtual_dataframe()

    assert virtual["label"].dtype == dataset["label"].dtype
    assert virtual["label"].tolist() == ["a", "b"]


def test_virtual_dataframe_keeps_category_dtype_of_studied_feature_edge_case() -> None:
    dataset = pd.DataFrame({"island": pd.Categorical(["A", "B", "A"]), "x": [1.0, 2.0, 3.0]})
    base = RegressionBaseConfiguration(model=lambda X: X["x"].to_numpy(float), dataset=dataset)
    context = ExplanationConfiguration(
        base, [CategoricalFeatureConfiguration.from_default(dataset, "island")]
    )

    virtual = context.virtual_dataframe()

    assert virtual["island"].dtype == dataset["island"].dtype
    assert virtual["island"].tolist() == ["A", "A", "A", "B", "B", "B"]


def test_virtual_dataframe_without_studied_features_is_the_reference_edge_case() -> None:
    context = ExplanationConfiguration(_base_configuration())

    pd.testing.assert_frame_equal(context.virtual_dataframe(), _base_dataset())


# ---------------------------------------------------------------------------
# get_grid (cached)
# ---------------------------------------------------------------------------


def test_get_grid_returns_the_same_cached_instance() -> None:
    context = ExplanationConfiguration(
        _base_configuration(), [NumericalFeatureConfiguration("age", np.array([0.0, 1.0]))]
    )

    assert context.get_grid() is context.get_grid()


def test_get_grid_axes_are_read_only() -> None:
    context = ExplanationConfiguration(
        _base_configuration(), [NumericalFeatureConfiguration("age", np.array([0.0, 1.0]))]
    )
    grid = context.get_grid()

    with pytest.raises(ValueError):
        grid["age"][0] = 5.0
    with pytest.raises(ValueError):
        grid["dataset_index"][0] = 5


# ---------------------------------------------------------------------------
# get_grid_predictions
# ---------------------------------------------------------------------------


def test_get_grid_predictions_cells_are_python_float_dictionaries() -> None:
    context = ExplanationConfiguration(
        _base_configuration(), [NumericalFeatureConfiguration("age", np.array([0.0, 1.0]))]
    )

    predictions = context.get_grid_predictions()

    assert predictions[0, 1] == {"target": 200.0}
    assert type(predictions[0, 1]["target"]) is float


def test_get_grid_predictions_for_classification_keys_every_class() -> None:
    from fgx.coring.configuring.basing import ClassificationBaseConfiguration

    dataset = pd.DataFrame({"x": [0.0, 1.0]})

    def model(frame: pd.DataFrame) -> np.ndarray:
        probability = frame["x"].to_numpy(float) / 2.0
        return np.column_stack([1.0 - probability, probability])

    base = ClassificationBaseConfiguration(model=model, dataset=dataset, class_names=["no", "yes"])
    context = ExplanationConfiguration(base, [NumericalFeatureConfiguration("x", np.array([2.0]))])

    predictions = context.get_grid_predictions()

    assert predictions[0, 0] == {"no": 0.0, "yes": 1.0}


def test_get_grid_predictions_calls_the_model_with_an_independent_copy() -> None:
    def mutating_model(frame: pd.DataFrame) -> np.ndarray:
        values = frame["age"].to_numpy(float)
        frame["age"] = -1.0
        return values

    base = RegressionBaseConfiguration(model=mutating_model, dataset=_base_dataset())
    context = ExplanationConfiguration(
        base, [NumericalFeatureConfiguration("age", np.array([3.0]))]
    )

    context.get_grid_predictions()

    assert context.virtual_dataframe()["age"].tolist() == [3.0, 3.0]


def test_get_grid_predictions_rejects_wrong_output_size() -> None:
    base = RegressionBaseConfiguration(model=lambda X: np.zeros(1), dataset=_base_dataset())
    context = ExplanationConfiguration(
        base, [NumericalFeatureConfiguration("age", np.array([0.0]))]
    )

    with pytest.raises(ValueError, match="expected"):
        context.get_grid_predictions()


def test_get_grid_predictions_keeps_one_array_per_class() -> None:
    from fgx.coring.configuring.PredictionHyperPlane import PredictionHyperPlane

    context = ExplanationConfiguration(
        _base_configuration(), [NumericalFeatureConfiguration("age", np.array([0.0, 1.0]))]
    )

    predictions = context.get_grid_predictions()

    assert isinstance(predictions, PredictionHyperPlane)
    np.testing.assert_array_equal(predictions.class_values("target"), [[100, 200], [101, 201]])


def test_get_grid_predictions_warns_about_nan_predictions() -> None:
    dataset = _base_dataset().assign(income=[100.0, np.nan])
    base = RegressionBaseConfiguration(model=lambda X: X["income"].to_numpy(float), dataset=dataset)
    context = ExplanationConfiguration(
        base, [NumericalFeatureConfiguration("age", [0.0, 1.0, 2.0])]
    )

    with pytest.warns(UserWarning, match="3 non-finite predictions .* out of 6"):
        context.get_grid_predictions()


def test_get_grid_predictions_warns_about_infinite_predictions() -> None:
    base = RegressionBaseConfiguration(
        model=lambda X: 1.0 / (X["age"].to_numpy(float) - 10.0), dataset=_base_dataset()
    )
    context = ExplanationConfiguration(base, [NumericalFeatureConfiguration("age", [10.0, 20.0])])

    with (
        np.errstate(divide="ignore"),
        pytest.warns(UserWarning, match="2 non-finite predictions"),
    ):
        context.get_grid_predictions()


def test_get_grid_predictions_does_not_warn_for_finite_or_non_numeric_output_edge_case() -> None:
    labels = RegressionBaseConfiguration(
        model=lambda X: np.where(X["age"] > 15.0, "old", "young"), dataset=_base_dataset()
    )
    contexts = [
        ExplanationConfiguration(
            _base_configuration(), [NumericalFeatureConfiguration("age", [1.0])]
        ),
        ExplanationConfiguration(labels, [NumericalFeatureConfiguration("age", [1.0, 20.0])]),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for context in contexts:
            context.get_grid_predictions()


def test_integer_column_labels_are_studied_through_their_string_names() -> None:
    from fgx.coring import ExplanationContext
    from fgx.explaining.summarizing import ExplanationSummary1D

    dataset = pd.DataFrame(np.column_stack([np.linspace(0.0, 1.0, 10), np.ones(10)]))
    base = RegressionBaseConfiguration(model=lambda X: X[0].to_numpy(float) + X[1], dataset=dataset)
    context = ExplanationConfiguration(
        base, [NumericalFeatureConfiguration("0", np.array([0.0, 1.0]))]
    )

    virtual = context.virtual_dataframe()
    summary = ExplanationSummary1D(ExplanationContext(context).generate("uniform"))

    assert list(virtual.columns) == [0, 1]
    assert virtual[0].tolist() == [0.0] * 10 + [1.0] * 10
    np.testing.assert_allclose(summary.pdp_curve().y, [1.0, 2.0])


# ---------------------------------------------------------------------------
# localities
# ---------------------------------------------------------------------------


def _numerical_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame({"a": rng.normal(size=40), "b": rng.uniform(size=40), "s": "text"})


def _configuration(
    features: list[NumericalFeatureConfiguration | CategoricalFeatureConfiguration],
    localities: object = None,
    dataset: pd.DataFrame | None = None,
) -> ExplanationConfiguration:
    frame = _numerical_dataset() if dataset is None else dataset
    base = RegressionBaseConfiguration(model=lambda X: np.zeros(len(X)), dataset=frame)
    return ExplanationConfiguration(base, features, localities)  # type: ignore[arg-type]


def test_localities_default_to_the_pdp_mpdp_and_lpdp_localities() -> None:
    features = [NumericalFeatureConfiguration("a", [0.0])]

    configuration = _configuration(features)

    expected = default_localities(_numerical_dataset(), features)
    assert list(configuration.locality_configurations) == list(expected)
    np.testing.assert_array_equal(
        configuration.locality("kernel").locality.bandwidth.matrix,
        expected["kernel"].locality.bandwidth.matrix,
    )


def test_localities_given_are_exactly_the_configured_ones() -> None:
    features = [
        NumericalFeatureConfiguration("a", [0.0]),
        NumericalFeatureConfiguration("b", [0.0]),
    ]
    joint = LocalityConfiguration.from_covariance(_numerical_dataset(), features)

    configuration = _configuration(features, {"joint": joint})

    assert dict(configuration.locality_configurations) == {"joint": joint}
    assert configuration.locality("joint") is joint
    with pytest.raises(KeyError, match="joint"):
        configuration.locality("kernel")


def test_localities_can_be_empty_and_are_read_only_edge_case() -> None:
    configuration = _configuration([NumericalFeatureConfiguration("a", [0.0])], {})

    assert dict(configuration.locality_configurations) == {}
    with pytest.raises(TypeError):
        configuration.locality_configurations["x"] = None  # type: ignore[index]


def test_localities_do_not_need_finite_studied_values_when_given_edge_case() -> None:
    dataset = pd.DataFrame({"a": [0.0, np.nan]})

    configuration = _configuration([NumericalFeatureConfiguration("a", [0.0])], {}, dataset)

    assert configuration.virtual_dataframe().shape == (2, 1)


@pytest.mark.parametrize(
    ("localities", "error", "match"),
    [
        ([("kernel", None)], TypeError, "map names"),
        ({1: LocalityConfiguration(["a"], UniformLocality())}, TypeError, "strings"),
        ({"kernel": UniformLocality()}, TypeError, "LocalityConfiguration"),
        ({"kernel": LocalityConfiguration(["b"], UniformLocality())}, ValueError, "studied"),
        ({"kernel": LocalityConfiguration(["b", "a"], UniformLocality())}, ValueError, "order"),
    ],
)
def test_localities_must_compare_the_studied_features_in_order(
    localities: object, error: type[Exception], match: str
) -> None:
    features = [
        NumericalFeatureConfiguration("a", [0.0]),
        NumericalFeatureConfiguration("b", [0.0]),
    ]

    with pytest.raises(error, match=match):
        _configuration(features, localities)


def test_default_localities_reject_missing_values_in_a_studied_feature() -> None:
    dataset = pd.DataFrame({"x": [0.0, np.nan], "z": [1.0, 2.0]})

    with pytest.raises(ValueError, match="'x'"):
        _configuration([NumericalFeatureConfiguration("x", [0.0])], dataset=dataset)


def test_default_localities_ignore_missing_values_in_non_studied_columns() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "z": [np.nan, "text"]})

    configuration = _configuration([NumericalFeatureConfiguration("x", [0.0])], dataset=dataset)

    assert configuration.reference_points().shape == (2, 1)


# ---------------------------------------------------------------------------
# reference_points and grid_points
# ---------------------------------------------------------------------------


def test_reference_points_are_the_studied_columns_in_configured_order() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "y": [5.0, 6.0], "s": ["a", "b"]})
    features = [
        NumericalFeatureConfiguration("y", [0.0]),
        NumericalFeatureConfiguration("x", [0.0]),
    ]

    points = _configuration(features, dataset=dataset).reference_points()

    np.testing.assert_array_equal(points, [[5.0, 0.0], [6.0, 1.0]])


def test_reference_points_encode_categories_and_are_read_only() -> None:
    dataset = pd.DataFrame({"c": ["b", "z", "a"]})
    feature = CategoricalFeatureConfiguration("c", np.array(["a", "b"]))

    points = _configuration([feature], {}, dataset).reference_points()

    np.testing.assert_array_equal(points, [[1.0], [-1.0], [0.0]])
    with pytest.raises(ValueError):
        points[0, 0] = 3.0


def test_reference_points_without_studied_features_have_no_columns_edge_case() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0]})

    assert _configuration([], dataset=dataset).reference_points().shape == (3, 0)


def test_reference_points_reject_non_numeric_numerical_features() -> None:
    dataset = pd.DataFrame({"x": ["a", "b"]})

    with pytest.raises(ValueError, match="numeric"):
        _configuration([NumericalFeatureConfiguration("x", [0.0])], {}, dataset).reference_points()


def test_reference_points_reject_missing_categories() -> None:
    dataset = pd.DataFrame({"c": ["A", None]})
    feature = CategoricalFeatureConfiguration("c", np.array(["A"]))

    with pytest.raises(ValueError, match="'c'"):
        _configuration([feature], {}, dataset).reference_points()


def test_grid_points_form_the_product_of_studied_values() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "c": ["u", "v"]})
    features = [
        NumericalFeatureConfiguration("x", [0.0, 0.5, 1.0]),
        CategoricalFeatureConfiguration("c", np.array(["u", "v"])),
    ]

    points = _configuration(features, dataset=dataset).grid_points()

    assert points.shape == (3, 2, 2)
    np.testing.assert_array_equal(points[1, 1], [0.5, 1.0])
    np.testing.assert_array_equal(points[2, 0], [1.0, 0.0])


def test_grid_points_single_feature_and_read_only() -> None:
    points = _configuration([NumericalFeatureConfiguration("a", [0.0, 1.0])]).grid_points()

    np.testing.assert_array_equal(points, [[0.0], [1.0]])
    with pytest.raises(ValueError):
        points[0, 0] = 1.0


def test_grid_points_without_studied_features_are_empty_edge_case() -> None:
    assert _configuration([]).grid_points().shape == (0,)


def test_grid_points_reject_unencodable_values() -> None:
    class TextConfiguration(NumericalFeatureConfiguration):
        def encode(self, values: object) -> np.ndarray:  # type: ignore[override]
            raise ValueError("cannot encode")

    with pytest.raises(ValueError, match="cannot encode"):
        _configuration([TextConfiguration("a", [0.0])], {}).grid_points()
