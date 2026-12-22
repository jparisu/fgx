from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from fgx.datasetting.classifying import PenguinsDatasetAsset
from fgx.datasetting.modeling import MODEL_PRESETS, SklearnModelBuilder
from fgx.datasetting.regressing import BikeSharingDatasetAsset
from fgx.mathing.randoming import RandomGenerator


def _mixed_frame() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.DataFrame(
        {
            "size": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "color": ["red", "blue", "red", "blue", "red", "blue", "red", "blue"],
        }
    )
    target = pd.Series(["a", "b", "a", "b", "a", "b", "a", "b"], name="label")
    return frame, target


# --- fit with raw text columns ---


def test_builder_encodes_text_columns_inside_the_model() -> None:
    frame, target = _mixed_frame()
    builder = SklearnModelBuilder(RandomForestClassifier(n_estimators=5, random_state=0))

    builder.fit(frame, target, problem_type="classification")
    probabilities = builder.prediction_callable()(frame)

    assert isinstance(builder.model(), Pipeline)
    assert probabilities.shape == (8, 2)
    assert builder.class_names() == ["a", "b"]


def test_builder_ignores_unseen_categories_at_prediction_time() -> None:
    frame, target = _mixed_frame()
    builder = SklearnModelBuilder(LogisticRegression())
    builder.fit(frame, target, problem_type="classification")

    unseen = pd.DataFrame({"size": [2.0], "color": ["green"]})

    assert builder.prediction_callable()(unseen).shape == (1, 2)


def test_builder_keeps_plain_estimator_for_numeric_frames() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    target = pd.Series([1.0, 3.0, 5.0, 7.0])
    estimator = LinearRegression()

    builder = SklearnModelBuilder(estimator)
    builder.fit(frame, target, problem_type="regression")

    assert builder.model() is estimator
    np.testing.assert_allclose(builder.prediction_callable()(frame), target.to_numpy())


def test_declared_numeric_categorical_column_is_one_hot_encoded() -> None:
    frame = pd.DataFrame({"code": [0, 1, 2, 0, 1, 2]})
    target = pd.Series([0.0, 10.0, 1.0, 0.0, 10.0, 1.0])

    builder = SklearnModelBuilder(LinearRegression(), categorical_features=["code"])
    builder.fit(frame, target, problem_type="regression")

    # A linear model fits the non-monotone codes exactly only after one-hot encoding.
    np.testing.assert_allclose(builder.prediction_callable()(frame), target.to_numpy(), atol=1e-9)


def test_scale_numeric_standardizes_before_the_estimator() -> None:
    frame = pd.DataFrame({"x": [0.0, 10.0, 20.0, 30.0]})
    target = pd.Series([0, 0, 1, 1])
    builder = SklearnModelBuilder(LogisticRegression(), scale_numeric=True)

    builder.fit(frame, target, problem_type="classification")
    preprocess = builder.model().named_steps["preprocess"]  # type: ignore[attr-defined]

    np.testing.assert_allclose(preprocess.transform(frame)["x"].mean(), 0.0, atol=1e-12)


def test_user_pipeline_is_not_encoded_twice() -> None:
    frame, target = _mixed_frame()
    user_pipeline = make_pipeline(
        _OneHotColor(), RandomForestClassifier(n_estimators=3, random_state=0)
    )

    builder = SklearnModelBuilder(user_pipeline)
    builder.fit(frame, target, problem_type="classification")

    assert builder.model() is user_pipeline


def test_scale_target_wraps_regressor() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    target = pd.Series([1000.0, 3000.0, 5000.0, 7000.0])

    builder = SklearnModelBuilder(LinearRegression(), scale_target=True)
    builder.fit(frame, target, problem_type="regression")

    assert isinstance(builder.model(), TransformedTargetRegressor)
    np.testing.assert_allclose(builder.prediction_callable()(frame), target.to_numpy())


def test_scale_numeric_with_array_input() -> None:
    builder = SklearnModelBuilder(LinearRegression(), scale_numeric=True)

    builder.fit(
        np.array([[0.0], [1.0], [2.0]]), pd.Series([0.0, 2.0, 4.0]), problem_type="regression"
    )  # type: ignore[arg-type]

    assert isinstance(builder.model(), Pipeline)


# --- presets ---


@pytest.mark.parametrize("preset", MODEL_PRESETS)
def test_every_preset_fits_penguins_with_text_island(preset: str) -> None:
    asset = PenguinsDatasetAsset()

    builder = SklearnModelBuilder.from_preset(preset, "classification", rng=0)
    builder.fit(asset.feature_dataframe(), asset.target_series(), problem_type="classification")
    probabilities = builder.prediction_callable()(asset.feature_dataframe())

    assert probabilities.shape == (342, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert builder.class_names() == ["Adelie", "Chinstrap", "Gentoo"]


@pytest.mark.parametrize("preset", MODEL_PRESETS)
def test_every_preset_fits_bike_sharing(preset: str) -> None:
    asset = BikeSharingDatasetAsset()

    builder = SklearnModelBuilder.from_preset(preset, "regression", rng=0)
    builder.fit(asset.feature_dataframe(), asset.target_series(), problem_type="regression")

    assert builder.prediction_callable()(asset.feature_dataframe()).shape == (728,)
    assert builder.class_names() is None


def test_preset_seed_comes_from_rng() -> None:
    first = SklearnModelBuilder.from_preset("random_forest", "regression", rng=RandomGenerator(5))
    second = SklearnModelBuilder.from_preset("random_forest", "regression", rng=5)
    expected = RandomGenerator(5).derive_seed()

    assert first._estimator.random_state == expected  # type: ignore[attr-defined]
    assert second._estimator.random_state == expected  # type: ignore[attr-defined]


def test_preset_fits_are_reproducible() -> None:
    asset = PenguinsDatasetAsset()
    predictions = []
    for _ in range(2):
        builder = SklearnModelBuilder.from_preset(
            "gradient_boosting", "classification", rng=3, n_estimators=10, subsample=0.5
        )
        builder.fit(asset.feature_dataframe(), asset.target_series(), problem_type="classification")
        predictions.append(builder.prediction_callable()(asset.feature_dataframe()))

    np.testing.assert_array_equal(predictions[0], predictions[1])


def test_preset_accepts_explicit_random_state_and_hyperparameters() -> None:
    builder = SklearnModelBuilder.from_preset(
        "random_forest", "classification", random_state=7, n_estimators=4
    )

    assert builder._estimator.random_state == 7  # type: ignore[attr-defined]
    assert builder._estimator.n_estimators == 4  # type: ignore[attr-defined]


def test_preset_scale_numeric_can_be_overridden() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    builder = SklearnModelBuilder.from_preset("linear", "regression", rng=0, scale_numeric=False)

    builder.fit(frame, pd.Series([0.0, 1.0, 2.0, 3.0]), problem_type="regression")

    assert not isinstance(builder.model(), Pipeline)


# --- error cases ---


def test_preset_builder_rejects_other_problem_type() -> None:
    builder = SklearnModelBuilder.from_preset("knn", "regression", rng=0)

    with pytest.raises(ValueError, match="created for regression"):
        builder.fit(
            pd.DataFrame({"x": [0.0, 1.0]}), pd.Series([0, 1]), problem_type="classification"
        )


def test_builder_rejects_unknown_problem_type() -> None:
    with pytest.raises(ValueError, match="problem_type"):
        SklearnModelBuilder(LinearRegression()).fit(
            pd.DataFrame({"x": [0.0]}), pd.Series([0.0]), problem_type="ranking"
        )


def test_builder_rejects_estimator_without_fit() -> None:
    with pytest.raises(ValueError, match="fit"):
        SklearnModelBuilder(object()).fit(
            pd.DataFrame({"x": [0.0]}), pd.Series([0.0]), problem_type="regression"
        )


def test_scale_target_rejected_for_classification() -> None:
    with pytest.raises(ValueError, match="scale_target"):
        SklearnModelBuilder(LogisticRegression(), scale_target=True).fit(
            pd.DataFrame({"x": [0.0, 1.0]}), pd.Series([0, 1]), problem_type="classification"
        )


def test_model_and_prediction_callable_require_fit() -> None:
    builder = SklearnModelBuilder(LinearRegression())

    with pytest.raises(ValueError, match="fit"):
        builder.model()
    with pytest.raises(ValueError, match="fit"):
        builder.prediction_callable()


def test_unknown_preset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model preset"):
        SklearnModelBuilder.from_preset("svm", "classification")


class _OneHotColor(OneHotEncoder):  # type: ignore[misc]
    """Encode only the ``color`` column, as a user's own preprocessing would."""

    def __init__(self) -> None:
        super().__init__(handle_unknown="ignore", sparse_output=False)

    def fit(self, X: pd.DataFrame, y: object = None) -> _OneHotColor:
        super().fit(X[["color"]])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        encoded = super().transform(X[["color"]])
        return np.column_stack((X[["size"]].to_numpy(dtype=float), encoded))


# --- cross-validated hyperparameter search ---


def _regression_frame(n: int = 120, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    generator = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "x": generator.uniform(-2.0, 2.0, n),
            "noise": generator.normal(size=n),
            "group": np.where(generator.uniform(size=n) > 0.5, "up", "down"),
        }
    )
    target = pd.Series(np.sin(2.0 * frame["x"]) + np.where(frame["group"] == "up", 1.0, 0.0))
    return frame, target


def test_search_picks_hyperparameters_from_the_grid_and_reports_the_cv_score() -> None:
    frame, target = _regression_frame()
    grid = {"max_depth": [1, 6], "n_estimators": [5, 20]}
    builder = SklearnModelBuilder.from_preset(
        "random_forest", "regression", search=grid, cv=3, rng=0
    )

    builder.fit(frame, target, problem_type="regression")

    best = builder.best_params()
    assert best is not None and set(best) == {"max_depth", "n_estimators"}
    assert best["max_depth"] in grid["max_depth"]
    assert best["n_estimators"] in grid["n_estimators"]
    assert best["max_depth"] == 6  # a depth-1 forest cannot follow sin(2x)
    score = builder.cv_score()
    assert score is not None and 0.0 < score <= 1.0
    fitted = builder.model()
    assert isinstance(fitted, Pipeline)
    assert fitted.named_steps["estimator"].max_depth == best["max_depth"]
    assert builder.prediction_callable()(frame).shape == (len(frame),)


def test_search_reaches_the_estimator_inside_a_scaled_target_regressor() -> None:
    frame, target = _regression_frame()
    builder = SklearnModelBuilder(
        KNeighborsRegressor(),
        scale_numeric=True,
        scale_target=True,
        search={"n_neighbors": [2, 40]},
        cv=3,
        rng=1,
    )

    builder.fit(frame, target, problem_type="regression")

    fitted = builder.model()
    assert isinstance(fitted, TransformedTargetRegressor)
    best = builder.best_params()
    assert best == {"n_neighbors": fitted.regressor_.named_steps["estimator"].n_neighbors}


def test_search_is_stratified_and_reproducible_for_classification() -> None:
    frame, target = _mixed_frame()
    frame = pd.concat([frame] * 3, ignore_index=True)
    target = pd.concat([target] * 3, ignore_index=True)

    def fitted(seed: int) -> SklearnModelBuilder:
        builder = SklearnModelBuilder.from_preset(
            "knn", "classification", search={"n_neighbors": [1, 3, 5]}, cv=3, rng=seed
        )
        builder.fit(frame, target, problem_type="classification")
        return builder

    first, second = fitted(7), fitted(7)

    assert first.best_params() == second.best_params()
    assert first.cv_score() == second.cv_score()
    assert first.class_names() == ["a", "b"]


def test_builder_without_search_reports_no_search_and_keeps_its_seed() -> None:
    frame, target = _regression_frame()
    builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=3)

    builder.fit(frame, target, problem_type="regression")

    assert builder.best_params() is None
    assert builder.cv_score() is None
    estimator = builder.model().named_steps["estimator"]
    assert estimator.random_state == RandomGenerator(3).derive_seed()


def test_search_rejects_unknown_hyperparameters() -> None:
    with pytest.raises(ValueError, match="unknown hyperparameter.*max_dept"):
        SklearnModelBuilder.from_preset("random_forest", "regression", search={"max_dept": [2]})


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"search": {"max_depth": []}}, "no value"),
        ({"search": {"max_depth": [2]}, "cv": 1}, "cv must be"),
    ],
)
def test_search_rejects_empty_grids_and_too_few_folds(options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SklearnModelBuilder.from_preset("random_forest", "regression", **options)


def test_search_needs_a_scikit_learn_estimator() -> None:
    class Plain:
        def fit(self, X: object, y: object) -> None: ...

        def predict(self, X: object) -> None: ...

    with pytest.raises(TypeError, match="get_params"):
        SklearnModelBuilder(Plain(), search={"depth": [1]})


# --- ordinal encoding and category order ---


def _encoded(builder: SklearnModelBuilder, frame: pd.DataFrame) -> pd.DataFrame:
    fitted = builder.model()
    assert isinstance(fitted, Pipeline)
    return fitted.named_steps["preprocess"].transform(frame)


def test_ordinal_encoding_gives_one_integer_column_per_category_column() -> None:
    frame, target = _mixed_frame()
    builder = SklearnModelBuilder(
        RandomForestClassifier(n_estimators=5, random_state=0), categorical_encoding="ordinal"
    )

    builder.fit(frame, target, problem_type="classification")

    encoded = _encoded(builder, frame)
    assert list(encoded.columns) == ["color", "size"]
    assert encoded["color"].tolist()[:2] == [1.0, 0.0]  # sorted: blue = 0, red = 1
    assert builder.prediction_callable()(frame).shape == (8, 2)


def test_category_order_sets_the_ordinal_codes_and_unseen_values_get_minus_one() -> None:
    frame, target = _mixed_frame()
    builder = SklearnModelBuilder.from_preset(
        "random_forest",
        "classification",
        rng=0,
        categorical_encoding="ordinal",
        category_order={"color": ["red", "blue"]},
        search={"max_depth": [1, 2]},
        cv=2,
    )

    builder.fit(frame, target, problem_type="classification")

    encoded = _encoded(
        builder, pd.DataFrame({"size": [1.0, 1.0, 1.0], "color": ["red", "blue", "green"]})
    )
    assert encoded["color"].tolist() == [0.0, 1.0, -1.0]
    assert builder.best_params() is not None


def test_one_hot_encoding_stays_the_default_edge_case() -> None:
    frame, target = _mixed_frame()
    builder = SklearnModelBuilder(LogisticRegression(), category_order={"color": ["red", "blue"]})

    builder.fit(frame, target, problem_type="classification")

    assert list(_encoded(builder, frame).columns) == ["color_red", "color_blue", "size"]


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"categorical_encoding": "target"}, "categorical_encoding must be one of"),
        ({"category_order": {"color": ["red"]}}, "misses the categories"),
        ({"category_order": {"size": [1.0, 2.0]}}, "not categorical"),
    ],
)
def test_invalid_categorical_encoding_options_raise(options: dict, match: str) -> None:
    frame, target = _mixed_frame()
    with pytest.raises(ValueError, match=match):
        SklearnModelBuilder(LogisticRegression(), **options).fit(
            frame, target, problem_type="classification"
        )


# --- native categories ---


def test_native_categories_reach_the_estimator_unencoded() -> None:
    data = BikeSharingDatasetAsset()
    X, y = data.feature_dataframe(), data.target_series()
    builder = SklearnModelBuilder(
        RandomForestRegressor(n_estimators=10, random_state=0), categorical_encoding="native"
    ).fit(X, y, problem_type="regression")

    model = builder.model()
    assert isinstance(model, RandomForestRegressor)  # no encoding pipeline
    assert set(model.get_params()["categorical_features"]) == {
        "season",
        "holiday",
        "workday",
        "weather",
    }
    assert builder.prediction_callable()(X.iloc[:3]).shape == (3,)


def test_native_categories_work_for_a_binary_classifier() -> None:
    data = PenguinsDatasetAsset()
    X, y = data.feature_dataframe(), (data.target_series() == "Adelie")
    builder = SklearnModelBuilder(
        RandomForestClassifier(n_estimators=10, random_state=0), categorical_encoding="native"
    ).fit(X, y, problem_type="classification")

    assert builder.prediction_callable()(X.iloc[:4]).shape == (4, 2)


def test_native_categories_without_categorical_columns_edge_case() -> None:
    X, y = _regression_frame()
    numeric = X.select_dtypes("number")
    builder = SklearnModelBuilder.from_preset(
        "random_forest", "regression", rng=0, categorical_encoding="native"
    ).fit(numeric, y, problem_type="regression")

    assert builder.model().get_params()["categorical_features"] is None


def test_native_categories_need_an_estimator_with_categorical_features() -> None:
    X, _ = _mixed_frame()
    builder = SklearnModelBuilder(KNeighborsRegressor(), categorical_encoding="native")

    with pytest.raises(ValueError, match="needs an estimator with categorical_features"):
        builder.fit(X, pd.Series(np.arange(len(X), dtype=float)), problem_type="regression")


def test_native_categories_reject_a_category_order() -> None:
    with pytest.raises(ValueError, match="native categories have no order"):
        SklearnModelBuilder(
            RandomForestClassifier(),
            categorical_encoding="native",
            category_order={"color": ["red", "blue"]},
        )
