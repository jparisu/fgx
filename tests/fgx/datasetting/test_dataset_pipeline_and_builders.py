from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.datasetting import DatasetPipeline
from fgx.datasetting.classifying import ToyClassificationDatasetAsset
from fgx.datasetting.modeling import ClosedFormModelBuilder, SklearnModelBuilder
from fgx.datasetting.regressing import ToyRegressionDatasetAsset


def test_closed_form_builder_returns_callable_and_preserves_class_names() -> None:
    builder = ClosedFormModelBuilder(
        predict_function=lambda X: np.column_stack((np.ones(len(X)), np.zeros(len(X)))),
        class_names=["yes", "no"],
    )
    dataset = ToyClassificationDatasetAsset(n=10)

    fitted = builder.fit(
        dataset.feature_dataframe(),
        dataset.target_series(),
        problem_type=dataset.problem_type(),
    )
    prediction = fitted.prediction_callable()(dataset.feature_dataframe())

    assert prediction.shape == (10, 2)
    assert fitted.class_names() == ["yes", "no"]


def test_sklearn_builder_defaults_to_predict_proba_for_classification() -> None:
    dataset = ToyClassificationDatasetAsset(n=40, seed=12)
    builder = SklearnModelBuilder(LogisticRegression(max_iter=500))

    builder.fit(
        dataset.feature_dataframe(),
        dataset.target_series(),
        problem_type="classification",
    )
    prediction = builder.prediction_callable()(dataset.feature_dataframe())

    assert prediction.ndim == 2
    assert prediction.shape[1] == 2


def test_sklearn_builder_defaults_to_predict_for_regression() -> None:
    dataset = ToyRegressionDatasetAsset(n=30, noise=0.0, seed=9)
    builder = SklearnModelBuilder(LinearRegression())

    builder.fit(
        dataset.feature_dataframe(),
        dataset.target_series(),
        problem_type="regression",
    )
    prediction = builder.prediction_callable()(dataset.feature_dataframe())

    assert prediction.ndim == 1
    assert prediction.shape[0] == 30


def test_sklearn_builder_raises_for_missing_prediction_method() -> None:
    dataset = ToyClassificationDatasetAsset(n=20)
    builder = SklearnModelBuilder(LogisticRegression(max_iter=200), prediction_method="missing")

    with pytest.raises(ValueError, match="prediction"):
        builder.fit(
            dataset.feature_dataframe(),
            dataset.target_series(),
            problem_type="classification",
        )


def test_dataset_pipeline_fit_and_base_configuration_for_regression() -> None:
    dataset = ToyRegressionDatasetAsset(n=25, noise=0.1, seed=17)
    pipeline = DatasetPipeline(dataset, SklearnModelBuilder(LinearRegression()))

    pipeline.fit()
    configuration = pipeline.base_configuration()

    assert pipeline.is_fitted()
    assert isinstance(configuration, RegressionBaseConfiguration)


def test_dataset_pipeline_fit_and_base_configuration_for_classification() -> None:
    dataset = ToyClassificationDatasetAsset(n=30, seed=8)
    pipeline = DatasetPipeline(dataset, SklearnModelBuilder(LogisticRegression(max_iter=500)))

    pipeline.fit()
    configuration = pipeline.base_configuration()

    assert isinstance(configuration, ClassificationBaseConfiguration)
    assert len(configuration.classes()) == 2


def test_dataset_pipeline_predict_callable_requires_fit_first() -> None:
    dataset = ToyRegressionDatasetAsset(n=20)
    pipeline = DatasetPipeline(dataset, SklearnModelBuilder(LinearRegression()))

    with pytest.raises(ValueError, match="fit"):
        pipeline.predict_callable()


def test_dataset_pipeline_base_configuration_requires_fit_first() -> None:
    dataset = ToyClassificationDatasetAsset(n=20)
    pipeline = DatasetPipeline(dataset, SklearnModelBuilder(LogisticRegression(max_iter=500)))

    with pytest.raises(ValueError, match="fit"):
        pipeline.base_configuration()
