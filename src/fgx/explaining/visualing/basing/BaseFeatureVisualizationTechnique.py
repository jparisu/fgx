"""Shared base class for single-feature visualization techniques."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting import DataPlotter


class BaseFeatureVisualizationTechnique(ABC):
    """Base helper for one-feature visual builders.

    Every technique in this module is intentionally constrained to a context
    with exactly one configured study feature.
    """

    def __init__(
        self,
        context: ExplanationContext,
        feature: str,
        *,
        locality_technique: str = "uniform",
        params: Mapping[str, Any] | None = None,
    ) -> None:
        self._context = context
        self._feature = feature
        self._locality_technique = locality_technique
        self._params: dict[str, Any] = dict(params) if params is not None else {}

        configuration = self._context.get_configuration()
        if configuration.features_to_study_length() != 1:
            raise ValueError(
                "Single-feature visualization techniques require exactly one study feature in the context. "
                f"Found {configuration.features_to_study_length()}."
            )

        self._feature_configuration = self._context.study_feature_configuration(feature)

    @property
    def feature(self) -> str:
        """Return the study-feature name represented by this technique."""
        return self._feature

    @property
    def feature_configuration(self) -> FeatureConfiguration:
        """Return the resolved study-feature configuration."""
        return self._feature_configuration

    def is_numeric_feature(self) -> bool:
        """Return whether the configured study feature is numeric."""
        return self._feature_configuration.is_numeric()

    def is_categorical_feature(self) -> bool:
        """Return whether the configured study feature is categorical."""
        return self._feature_configuration.is_categorical()

    def real_feature_values(self) -> np.ndarray:
        """Return study-feature values from the real dataset."""
        return np.asarray(self._context.study_feature_values(feature=self._feature, source="data"))

    def grid_feature_values(self) -> np.ndarray:
        """Return configured study-feature grid values."""
        return np.asarray(self._context.study_feature_values(feature=self._feature, source="grid"))

    def encode_categories(self, values: np.ndarray) -> np.ndarray:
        """Encode categorical values to index positions based on configured grid order."""
        categories = np.asarray(self.grid_feature_values())
        category_to_index = {category: float(idx) for idx, category in enumerate(categories.tolist())}

        encoded: list[float] = []
        for raw in np.asarray(values).tolist():
            if raw not in category_to_index:
                category_to_index[raw] = float(len(category_to_index))
            encoded.append(category_to_index[raw])

        return np.asarray(encoded, dtype=float)

    @staticmethod
    def merge_params(defaults: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
        """Return merged plotting params where user values override defaults."""
        merged = dict(defaults)
        merged.update(overrides)
        return merged

    @abstractmethod
    def build(self) -> DataPlotter:
        """Return a plotter that represents the implemented visualization technique."""
