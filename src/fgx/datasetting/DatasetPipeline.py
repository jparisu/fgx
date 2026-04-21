"""Pipeline connecting a dataset asset and model builder."""

from __future__ import annotations

from collections.abc import Callable

from numpy import ndarray
from pandas import DataFrame

from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.datasetting.classifying import ClassificationDatasetAsset
from fgx.datasetting.DatasetAsset import DatasetAsset
from fgx.datasetting.modeling import ModelBuilder


class DatasetPipeline:
    """Coordinate fitting and base-configuration export for one dataset."""

    def __init__(self, dataset_asset: DatasetAsset, model_builder: ModelBuilder) -> None:
        self._dataset_asset = dataset_asset
        self._model_builder = model_builder
        self._is_fitted = False
        self._predict_callable: Callable[[DataFrame | ndarray], ndarray] | None = None

    def fit(self) -> DatasetPipeline:
        """Fit or validate the attached builder against the dataset asset."""
        features = self._dataset_asset.feature_dataframe()
        target = self._dataset_asset.target_series()
        self._model_builder.fit(features, target, problem_type=self._dataset_asset.problem_type())
        self._predict_callable = self._model_builder.prediction_callable()
        self._is_fitted = True
        return self

    def predict_callable(self) -> Callable[[DataFrame | ndarray], ndarray]:
        """Return the fitted prediction callable."""
        if not self._is_fitted or self._predict_callable is None:
            raise ValueError("Pipeline must be fit before requesting predict_callable")
        return self._predict_callable

    def base_configuration(self) -> BaseConfiguration:
        """Create the matching classification/regression base configuration."""
        if not self._is_fitted:
            raise ValueError("Pipeline must be fit before requesting base_configuration")

        features = self._dataset_asset.feature_dataframe()
        predict_callable = self.predict_callable()
        problem_type = self._dataset_asset.problem_type()

        if problem_type == "classification":
            class_names = self._model_builder.class_names()
            if isinstance(self._dataset_asset, ClassificationDatasetAsset):
                class_names = self._dataset_asset.class_names() or class_names
            return ClassificationBaseConfiguration(
                model=predict_callable,
                dataset=features,
                class_names=class_names,
            )

        if problem_type == "regression":
            return RegressionBaseConfiguration(model=predict_callable, dataset=features)

        raise ValueError(f"Unsupported problem_type '{problem_type}'")

    def dataset_asset(self) -> DatasetAsset:
        """Return attached dataset asset."""
        return self._dataset_asset

    def model_builder(self) -> ModelBuilder:
        """Return attached model builder."""
        return self._model_builder

    def is_fitted(self) -> bool:
        """Return whether pipeline fit has completed."""
        return self._is_fitted
