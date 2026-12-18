from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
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
