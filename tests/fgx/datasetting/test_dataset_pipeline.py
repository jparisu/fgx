"""Tests of the DatasetPipeline preprocessing: split, missing values, scoring."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from fgx.coring.configuring.basing import ClassificationBaseConfiguration
from fgx.datasetting import (
    ClassificationDatasetAsset,
    DatasetPipeline,
    PenguinsDatasetAsset,
    RegressionDatasetAsset,
    SklearnModelBuilder,
)
from fgx.datasetting.DatasetPipeline import _accuracy, _infinities_as_missing
from fgx.datasetting.modeling import ClosedFormModelBuilder
from fgx.mathing.randoming import set_seed


def _regression_asset(n: int = 40) -> RegressionDatasetAsset:
    x = np.linspace(0.0, 1.0, n)
    frame = pd.DataFrame({"x": x, "group": np.where(x > 0.5, "high", "low"), "y": 2.0 * x})
    return RegressionDatasetAsset.from_dataframe(frame, "y", dataset_name="line")


def _classification_asset() -> ClassificationDatasetAsset:
    labels = ["a"] * 30 + ["b"] * 10
    frame = pd.DataFrame({"x": np.arange(40, dtype=float), "label": labels})
    return ClassificationDatasetAsset.from_dataframe(frame, "label")


def _linear_builder() -> SklearnModelBuilder:
    return SklearnModelBuilder(LinearRegression())


# --- split ---


def test_split_sizes_and_reference_rows_follow_test_size() -> None:
    pipeline = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.25, rng=0)
    pipeline.fit()

    assert len(pipeline.train_features()) == 30
    assert len(pipeline.test_features()) == 10
    assert len(pipeline.test_target()) == 10
    assert pipeline.test_features().index.tolist() == list(range(10))
    assert len(pipeline.base_configuration().dataset) == 10


def test_split_is_reproducible_from_the_seed() -> None:
    first = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.5, rng=3).fit()
    second = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.5, rng=3).fit()
    other = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.5, rng=4).fit()

    pd.testing.assert_frame_equal(first.test_features(), second.test_features())
    assert not first.test_features().equals(other.test_features())


def test_refitting_reuses_the_same_split() -> None:
    pipeline = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.5)
    before = pipeline.fit().test_features()

    pd.testing.assert_frame_equal(before, pipeline.fit().test_features())


def test_default_rng_split_is_reproducible_after_set_seed() -> None:
    set_seed(10)
    first = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.5).fit()
    set_seed(10)
    second = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.5).fit()
    set_seed(42)

    pd.testing.assert_frame_equal(first.test_features(), second.test_features())


def test_classification_split_is_stratified_by_default() -> None:
    builder = ClosedFormModelBuilder(
        lambda X: np.column_stack((np.ones(len(X)), np.zeros(len(X)))), class_names=["a", "b"]
    )

    pipeline = DatasetPipeline(_classification_asset(), builder, test_size=0.5, rng=1).fit()

    assert pipeline.test_target().value_counts().to_dict() == {"a": 15, "b": 5}
    assert pipeline.test_score() == pytest.approx(0.75)


def _uniform_builder(classes: list[str]) -> ClosedFormModelBuilder:
    return ClosedFormModelBuilder(
        lambda X: np.full((len(X), len(classes)), 1.0 / len(classes)), class_names=classes
    )


def test_a_class_with_a_single_row_gives_an_unstratified_split_with_a_warning() -> None:
    frame = pd.DataFrame({"x": np.arange(41.0), "label": ["a"] * 30 + ["b"] * 10 + ["rare"]})
    asset = ClassificationDatasetAsset.from_dataframe(frame, "label")
    pipeline = DatasetPipeline(asset, _uniform_builder(["a", "b", "rare"]), test_size=0.5, rng=1)

    with pytest.warns(UserWarning, match="not stratified: the class 'rare' has a single row"):
        pipeline.fit()

    assert len(pipeline.test_target()) == 21
    assert len(pipeline.train_target()) == 20


def test_too_few_test_rows_for_every_class_give_an_unstratified_split() -> None:
    frame = pd.DataFrame({"x": np.arange(12.0), "label": ["a", "b", "c", "d"] * 3})
    asset = ClassificationDatasetAsset.from_dataframe(frame, "label")
    pipeline = DatasetPipeline(asset, _uniform_builder(["a", "b", "c", "d"]), test_size=0.2, rng=0)

    with pytest.warns(UserWarning, match="the 3 test and 9 training rows cannot each hold all 4"):
        pipeline.fit()

    assert len(pipeline.test_target()) == 3


def test_classes_with_two_rows_keep_the_stratified_split_edge_case() -> None:
    frame = pd.DataFrame({"x": np.arange(8.0), "label": ["a", "b"] * 4})
    asset = ClassificationDatasetAsset.from_dataframe(frame, "label")
    pipeline = DatasetPipeline(asset, _uniform_builder(["a", "b"]), test_size=0.5, rng=2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pipeline.fit()

    assert pipeline.test_target().value_counts().to_dict() == {"a": 2, "b": 2}


def test_without_test_size_every_row_is_training_and_reference() -> None:
    pipeline = DatasetPipeline(_regression_asset(), _linear_builder()).fit()

    assert len(pipeline.train_features()) == 40
    assert pipeline.test_features().empty
    assert pipeline.test_score() is None
    assert len(pipeline.base_configuration().dataset) == 40


def test_base_configuration_split_choices() -> None:
    pipeline = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.25, rng=0).fit()

    assert len(pipeline.base_configuration("train").dataset) == 30
    assert len(pipeline.base_configuration("test").dataset) == 10
    combined = pipeline.base_configuration("all").dataset
    assert len(combined) == 40
    assert list(combined.dtypes) == list(pipeline.train_features().dtypes)


# --- missing values ---


def _asset_with_missing_values() -> RegressionDatasetAsset:
    frame = pd.DataFrame(
        {
            "x": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
            "color": ["red", "red", None, "blue", "red", "blue"],
            "y": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0],
        }
    )
    return RegressionDatasetAsset.from_dataframe(frame, "y")


def test_missing_drop_removes_incomplete_rows_and_missing_targets() -> None:
    pipeline = DatasetPipeline(_asset_with_missing_values(), _linear_builder()).fit()

    assert pipeline.train_target().tolist() == [1.0, 5.0, 6.0]
    assert not pipeline.train_features().isna().any().any()


def test_missing_impute_uses_training_median_and_most_frequent() -> None:
    pipeline = DatasetPipeline(_asset_with_missing_values(), _linear_builder(), missing="impute")
    pipeline.fit()
    features = pipeline.train_features()

    assert pipeline.train_target().tolist() == [1.0, 2.0, 3.0, 5.0, 6.0]
    assert features.loc[1, "x"] == pytest.approx(np.median([1.0, 3.0, 5.0, 6.0]))
    assert features.loc[2, "color"] == "red"


def test_missing_impute_fills_the_test_part_with_training_values() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan] * 5, "y": np.arange(20.0)})
    asset = RegressionDatasetAsset.from_dataframe(frame, "y")

    pipeline = DatasetPipeline(
        asset, _linear_builder(), missing="impute", test_size=0.5, rng=0
    ).fit()
    train_median = np.nanmedian(frame.loc[frame["y"].isin(pipeline.train_target()), "x"].to_numpy())

    assert not pipeline.test_features().isna().any().any()
    filled = pipeline.test_features()["x"][~pipeline.test_features()["x"].isin([1.0, 2.0, 3.0])]
    assert (filled == train_median).all()


def test_missing_impute_rejects_column_without_values() -> None:
    frame = pd.DataFrame({"x": [np.nan, np.nan], "z": [1.0, 2.0], "y": [1.0, 2.0]})
    asset = RegressionDatasetAsset.from_dataframe(frame, "y")

    with pytest.raises(ValueError, match="'x' has no observed value .*; drop the column"):
        DatasetPipeline(asset, _linear_builder(), missing="impute").fit()


def _asset_with_infinities() -> RegressionDatasetAsset:
    frame = pd.DataFrame(
        {
            "x": [1.0, np.inf, 3.0, 4.0, -np.inf, 6.0],
            "n": [1, 2, 3, 4, 5, 6],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    return RegressionDatasetAsset.from_dataframe(frame, "y")


def test_infinite_values_are_imputed_like_missing_values() -> None:
    pipeline = DatasetPipeline(_asset_with_infinities(), _linear_builder(), missing="impute").fit()
    features = pipeline.train_features()

    assert features["x"].tolist() == [1.0, 3.5, 3.0, 4.0, 3.5, 6.0]
    assert features["n"].dtype == np.int64


def test_infinite_values_drop_their_rows_like_missing_values() -> None:
    pipeline = DatasetPipeline(_asset_with_infinities(), _linear_builder(), missing="drop").fit()

    assert pipeline.train_target().tolist() == [1.0, 3.0, 4.0, 6.0]


def test_infinite_values_leave_the_asset_and_finite_tables_unchanged_edge_case() -> None:
    asset = _asset_with_infinities()
    DatasetPipeline(asset, _linear_builder(), missing="impute").fit()
    finite = _regression_asset().feature_dataframe()

    assert np.isinf(asset.feature_dataframe()["x"]).sum() == 2
    assert _infinities_as_missing(finite) is finite


def test_a_column_of_infinite_values_cannot_be_imputed() -> None:
    frame = pd.DataFrame(
        {"x": [np.inf, -np.inf, np.inf], "z": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}
    )
    asset = RegressionDatasetAsset.from_dataframe(frame, "y")

    with pytest.raises(ValueError, match="'x' has no observed value"):
        DatasetPipeline(asset, _linear_builder(), missing="impute").fit()


def test_missing_drop_rejects_dataset_without_complete_rows() -> None:
    frame = pd.DataFrame({"x": [np.nan, np.nan], "y": [1.0, 2.0]})
    asset = RegressionDatasetAsset.from_dataframe(frame, "y")

    with pytest.raises(ValueError, match="no rows"):
        DatasetPipeline(asset, _linear_builder()).fit()


# --- scoring and accessors ---


def test_test_score_is_r2_for_regression() -> None:
    pipeline = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.25, rng=0).fit()

    assert pipeline.test_score() == pytest.approx(1.0)
    assert pipeline.fitted_model() is pipeline.model_builder().model()


def test_test_score_of_closed_form_regression_model() -> None:
    builder = ClosedFormModelBuilder(lambda X: 2.0 * X["x"].to_numpy())

    pipeline = DatasetPipeline(_regression_asset(), builder, test_size=0.25, rng=0).fit()

    assert pipeline.test_score() == pytest.approx(1.0)


def test_penguins_pipeline_scores_accuracy_and_keeps_island_as_text() -> None:
    builder = SklearnModelBuilder.from_preset(
        "random_forest", "classification", rng=2, n_estimators=20, max_depth=4
    )
    pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=2).fit()
    configuration = pipeline.base_configuration()

    assert isinstance(configuration, ClassificationBaseConfiguration)
    assert configuration.classes() == ["Adelie", "Chinstrap", "Gentoo"]
    assert configuration.dataset["island"].dtype != float
    score = pipeline.test_score()
    assert score is not None and score > 0.9


def test_dataset_class_names_yield_to_model_when_counts_differ() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "label": [0, 1, 0, 1]})
    asset = ClassificationDatasetAsset.from_dataframe(frame, "label", class_names=["a", "b", "c"])
    builder = ClosedFormModelBuilder(
        lambda X: np.column_stack((np.ones(len(X)), np.zeros(len(X)))), class_names=["no", "yes"]
    )

    configuration = DatasetPipeline(asset, builder).fit().base_configuration()

    assert configuration.classes() == ["no", "yes"]


def test_text_labels_keep_the_model_column_order() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0] * 3, "label": ["dog", "cat"] * 6})
    asset = ClassificationDatasetAsset.from_dataframe(frame, "label", class_names=["dog", "cat"])
    builder = SklearnModelBuilder(LogisticRegression())

    pipeline = DatasetPipeline(asset, builder).fit()

    assert pipeline.base_configuration().classes() == ["cat", "dog"]


def test_label_codes_take_the_dataset_class_names() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0] * 3, "label": [0, 1] * 6})
    asset = ClassificationDatasetAsset.from_dataframe(frame, "label", class_names=["no", "yes"])

    pipeline = DatasetPipeline(asset, SklearnModelBuilder(LogisticRegression())).fit()

    assert pipeline.base_configuration().classes() == ["no", "yes"]


@pytest.mark.parametrize(
    ("predictions", "labels", "names", "expected"),
    [
        (np.array([[0.9, 0.1], [0.2, 0.8]]), [0, 1], None, 1.0),
        (np.array([[0.9, 0.1], [0.2, 0.8]]), ["x", "x"], ["x", "y"], 0.5),
        (np.array(["a", "b"]), ["a", "a"], None, 0.5),
        (np.array([[0.9, 0.1]]), ["unknown"], ["x", "y"], None),
    ],
)
def test_accuracy_of_generic_predictions(
    predictions: np.ndarray, labels: list[object], names: list[str] | None, expected: float | None
) -> None:
    assert _accuracy(predictions, pd.Series(labels), names) == expected


# --- error cases ---


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"test_size": 1.0}, "test_size"),
        ({"test_size": -0.1}, "test_size"),
        ({"missing": "zero"}, "missing"),
        ({"stratify": True}, "stratify"),
    ],
)
def test_pipeline_rejects_invalid_options(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        DatasetPipeline(_regression_asset(), _linear_builder(), **kwargs)  # type: ignore[arg-type]


def test_pipeline_rejects_invalid_rng() -> None:
    with pytest.raises(TypeError, match="rng"):
        DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.5, rng="0")  # type: ignore[arg-type]


def test_accessors_require_fit() -> None:
    pipeline = DatasetPipeline(_regression_asset(), _linear_builder(), test_size=0.5, rng=0)

    for accessor in (
        pipeline.train_features,
        pipeline.train_target,
        pipeline.test_features,
        pipeline.test_target,
        pipeline.test_score,
        pipeline.fitted_model,
    ):
        with pytest.raises(ValueError, match="fit"):
            accessor()


def test_base_configuration_rejects_unknown_or_missing_split() -> None:
    pipeline = DatasetPipeline(_regression_asset(), _linear_builder()).fit()

    with pytest.raises(ValueError, match="split"):
        pipeline.base_configuration("validation")
    with pytest.raises(ValueError, match="test_size"):
        pipeline.base_configuration("test")
