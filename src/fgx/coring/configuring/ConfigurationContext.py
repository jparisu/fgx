"""Context object that combines base and feature configurations."""

from __future__ import annotations

from collections.abc import Hashable
from itertools import product

import numpy as np
from pandas import DataFrame, concat

from fgx.coring.configuring.basing import BaseConfiguration
from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.mathing.dataholding import Grid, HyperPlane


class ConfigurationContext:
    """Combine base and feature configurations to build a virtual dataset.

    The context expands the reference dataset into every combination of studied
    feature values, preserving the original row values for all non-studied
    features. The resulting tabular expansion is then reused to derive a
    matching :class:`Grid` and grid-aligned model predictions.
    """

    def __init__(
        self,
        base_configuration: BaseConfiguration,
        feature_configurations: list[FeatureConfiguration],
    ) -> None:
        """Initialize the configuration context.

        Args:
            base_configuration: Base model-and-dataset configuration.
            feature_configurations: Ordered feature configurations describing
                which features are studied and which candidate values to use.

        Raises:
            ValueError: If any studied feature is missing from the base
                configuration dataset.
        """
        available_features = set(base_configuration.features())
        for feature_configuration in feature_configurations:
            if feature_configuration.study_feature not in available_features:
                missing_feature = feature_configuration.study_feature
                raise ValueError(
                    f"Feature '{missing_feature}' is missing from the base configuration"
                )

        self.base_configuration = base_configuration
        self.feature_configurations = feature_configurations

    def features_to_study(self) -> list[str]:
        """Return the configured study-feature names in their configured order."""
        return [
            feature_configuration.study_feature
            for feature_configuration in self.feature_configurations
        ]

    def non_study_features(self) -> list[str]:
        """Return the base-configuration features not marked for study."""
        studied_features = set(self.features_to_study())
        return [
            feature
            for feature in self.base_configuration.features()
            if feature not in studied_features
        ]

    def virtual_dataframe(self) -> DataFrame:
        """Return the expanded virtual dataset used for prediction generation.

        Each study-feature value combination produces one full copy of the
        reference dataset, with studied columns overwritten by the combination
        values while non-studied columns keep their original row values.
        """
        base_dataframe = self._base_dataframe()
        if len(self.feature_configurations) == 0:
            return base_dataframe.copy()

        combination_frames: list[DataFrame] = []
        feature_values = [
            feature_configuration.feature_values
            for feature_configuration in self.feature_configurations
        ]

        for combination in product(*feature_values):
            combination_frame = base_dataframe.copy()
            for feature_configuration, value in zip(
                self.feature_configurations,
                combination,
                strict=False,
            ):
                combination_frame[feature_configuration.study_feature] = value
            combination_frames.append(combination_frame)

        return concat(combination_frames, ignore_index=True)

    def get_grid(self) -> Grid:
        """Return the grid matching the virtual dataset expansion order.

        Grid axes follow the configured study-feature order, and the final axis
        is ``"dataset_index"`` for the original reference-row position.
        """
        axes: dict[Hashable, np.ndarray] = {
            feature_configuration.study_feature: np.asarray(feature_configuration.feature_values)
            for feature_configuration in self.feature_configurations
        }
        axes["dataset_index"] = np.arange(len(self._base_dataframe()), dtype=int)
        return Grid(axes)

    def get_grid_predictions(self) -> HyperPlane:
        """Return grid-aligned predictions for the virtual dataset."""
        grid = self.get_grid()
        virtual_dataframe = self.virtual_dataframe()
        if isinstance(self.base_configuration.dataset, DataFrame):
            prediction_input: DataFrame | np.ndarray = virtual_dataframe
        else:
            prediction_input = virtual_dataframe.to_numpy()

        predictions_by_class = self.base_configuration.predict(prediction_input)
        grid_shape = grid.shape()
        flat_size = int(np.prod(grid_shape))

        reshaped_predictions: dict[str, np.ndarray] = {}
        for class_name, values in predictions_by_class.items():
            class_values = np.asarray(values)
            if class_values.size != flat_size:
                raise ValueError(
                    f"Predictions for class '{class_name}' have size {class_values.size}, "
                    f"expected {flat_size}"
                )
            reshaped_predictions[class_name] = class_values.reshape(grid_shape)

        hyperplane_values = np.empty(grid_shape, dtype=object)
        for indices in np.ndindex(grid_shape):
            hyperplane_values[indices] = {
                class_name: _to_python_scalar(class_values[indices])
                for class_name, class_values in reshaped_predictions.items()
            }

        return HyperPlane(grid, hyperplane_values)

    def _base_dataframe(self) -> DataFrame:
        """Return the base dataset as a DataFrame with stable feature names."""
        dataset = self.base_configuration.dataset
        if isinstance(dataset, DataFrame):
            return dataset.copy()

        array_dataset = np.asarray(dataset)
        if array_dataset.ndim == 1:
            array_dataset = array_dataset.reshape(-1, 1)
        return DataFrame(array_dataset, columns=self.base_configuration.features())


def _to_python_scalar(value: object) -> object:
    """Return a Python scalar when the value exposes ``item()``."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return value
    return value
