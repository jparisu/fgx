"""Core explainability configuration and expensive-data builders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.mathing.dataholding.Grid import Grid
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes
from fgx.utilizing.decorating.cache import cache_method


@dataclass
class CoreConfiguration:
    """Configuration object used by coring prediction/locality contexts.

    Attributes:
        base: Base model/data configuration.
        study_features: Feature configurations that define the study grid.
    """

    base: BaseConfiguration
    study_features: list[FeatureConfiguration]

    def check(self, throw: bool = True) -> bool:
        """Validate base and feature configurations.

        Args:
            throw: If ``True``, raise an exception on invalid state.

        Returns:
            bool: ``True`` when valid, else ``False`` if ``throw=False``.
        """
        if not self.base.check(throw=throw):
            return False

        if len(self.study_features) == 0:
            if throw:
                raise ValueError("At least one study feature must be provided.")
            return False

        names = [feature.study_feature for feature in self.study_features]
        if len(set(names)) != len(names):
            if throw:
                raise ValueError("Study feature names must be unique.")
            return False

        base_features = set(self.base.features())
        for feature in self.study_features:
            if feature.study_feature not in base_features:
                if throw:
                    raise ValueError(f"Study feature '{feature.study_feature}' is not present in base dataframe.")
                return False
            if not feature.check(throw=throw):
                return False

        return True

    def features_to_study(self) -> list[str]:
        """Return names of configured study features.

        Returns:
            list[str]: Study feature names.
        """
        return [feature.study_feature for feature in self.study_features]

    def features_to_study_length(self) -> int:
        """Return number of study features.

        Returns:
            int: Number of study features.
        """
        return len(self.study_features)

    def has_categorical_features(self) -> bool:
        """Return whether any study feature is categorical.

        Returns:
            bool: ``True`` if at least one feature is categorical.
        """
        return any(feature.is_categorical() for feature in self.study_features)

    @cache_method
    def get_grid(self) -> Grid:
        """Create the study-feature grid.

        Returns:
            Grid: Grid with one dimension per study feature.
        """
        return Grid(
            grid=[np.asarray(feature.feature_values) for feature in self.study_features],
            dimension_names=self.features_to_study(),
        )

    @cache_method
    def get_grid_dataframe(self) -> pd.DataFrame:
        """Create prediction dataframe by crossing grid points with original instances.

        Returns:
            pd.DataFrame: Expanded dataframe ready for model prediction.
        """
        study_names = self.features_to_study()
        study_values = [np.asarray(feature.feature_values) for feature in self.study_features]

        grid_points = pd.MultiIndex.from_product(study_values, names=study_names).to_frame(index=False)

        non_study = self.non_study_features()
        if non_study:
            right = self.base.df_X[non_study].assign(_merge_key=1)
        else:
            right = pd.DataFrame({"_merge_key": [1]})

        dataframe = grid_points.assign(_merge_key=1).merge(right, on="_merge_key").drop(columns="_merge_key")
        return dataframe[self.base.features()]

    @cache_method
    def get_grid_predictions(self) -> list[StackedHyperPlanes]:
        """Return model predictions over the study grid, grouped per original instance.

        Returns:
            list[StackedHyperPlanes]: One stacked output per model output channel.

        Raises:
            ValueError: If predicted output length does not match grid expansion.
        """
        grid = self.get_grid()
        to_predict = self.get_grid_dataframe()
        predictions = self.base.predict(to_predict)

        n_instances = len(self.base.df_X)
        grid_shape = grid.shape()
        grid_size = int(np.prod(grid_shape, dtype=int))

        result: list[StackedHyperPlanes] = []
        for output_idx, output_predictions in enumerate(predictions):
            flat = np.asarray(output_predictions, dtype=float).reshape(-1)
            expected = grid_size * n_instances
            if flat.shape[0] != expected:
                raise ValueError(
                    "Prediction length does not match grid size times number of instances. "
                    f"Expected {expected}, got {flat.shape[0]} for output index {output_idx}."
                )

            by_grid_then_instance = flat.reshape(grid_size, n_instances)
            by_instance = by_grid_then_instance.T.reshape((n_instances, *grid_shape))
            targets = [np.asarray(by_instance[idx], dtype=float) for idx in range(n_instances)]
            result.append(
                StackedHyperPlanes(
                    base=grid,
                    targets=targets,
                    plane_names=[f"sample_{idx}" for idx in range(n_instances)],
                )
            )

        return result

    def non_study_features(self) -> list[str]:
        """Return names of features not included in study features.

        Returns:
            list[str]: Non-study feature names.
        """
        study_set = set(self.features_to_study())
        return [feature for feature in self.base.features() if feature not in study_set]

    def study_feature_dataframe(self) -> pd.DataFrame:
        """Return dataframe with study-feature columns only.

        Returns:
            pd.DataFrame: Sub-dataframe with study features.
        """
        return self.base.df_X[self.features_to_study()]

    def predict_with_modifications(self, point: np.ndarray | float | int) -> list[np.ndarray]:
        """Predict outputs after replacing study-feature columns with ``point`` values.

        Args:
            point: Replacement value(s) for study features.

        Returns:
            list[np.ndarray]: Predicted output vectors.

        Raises:
            ValueError: If point dimension does not match number of study features.
        """
        feature_names = self.features_to_study()
        point_values = np.asarray(point)

        if len(feature_names) == 1 and point_values.ndim == 0:
            point_values = np.asarray([point_values.item()])

        point_values = point_values.reshape(-1)
        if len(point_values) != len(feature_names):
            raise ValueError(
                f"Point dimension {len(point_values)} does not match number of study features {len(feature_names)}."
            )

        modified = self.base.df_X.copy()
        modified[feature_names] = point_values

        predictions = self.base.predict(modified)
        return [np.asarray(output).reshape(-1) for output in predictions]
