"""High-level context composing prediction and locality contexts."""

from __future__ import annotations

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.locality.LocalityContext import LocalityContext
from fgx.coring.predicting.PredictionsContext import PredictionsContext
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes
from fgx.mathing.localiting.locality import Locality, MarginalLocality, MultidimensionalLocality
from fgx.mathing.localiting.MarginalDivision import MarginalDivision
from fgx.utilizing.decorating.cache import cache_method


class ExplanationContext:
    """Facade combining prediction grades and locality techniques.

    Args:
        configuration: Core configuration used by prediction and locality contexts.
        predictions_context: Optional external predictions context.
        locality_context: Optional external locality context.
        default_locality_configurations: Whether default localities are auto-registered.
    """

    def __init__(
        self,
        configuration: CoreConfiguration,
        predictions_context: PredictionsContext | None = None,
        locality_context: LocalityContext | None = None,
        default_locality_configurations: bool = True,
    ) -> None:
        """Initialize the explainer context.

        Args:
            configuration: Core configuration used by prediction and locality contexts.
            predictions_context: Optional external predictions context.
            locality_context: Optional external locality context.
            default_locality_configurations: Whether default localities are auto-registered.

        Returns:
            None
        """
        self._configuration = configuration
        self._predictions_context = predictions_context or PredictionsContext(configuration)
        self._locality_context = locality_context or LocalityContext(
            configuration,
            register_default_localities=default_locality_configurations,
        )

    def get_configuration(self) -> CoreConfiguration:
        """Return backing core configuration.

        Returns:
            CoreConfiguration: Backing configuration.
        """
        return self._configuration

    def get_predictions_context(self) -> PredictionsContext:
        """Return prediction context.

        Returns:
            PredictionsContext: Prediction context instance.
        """
        return self._predictions_context

    def get_locality_context(self) -> LocalityContext:
        """Return locality context.

        Returns:
            LocalityContext: Locality context instance.
        """
        return self._locality_context

    def raw_prediction_result(self, grade: int = 0, output_names: list[str] | None = None) -> FGXplanation:
        """Return raw predictions wrapped in ``FGXplanation``.

        Args:
            grade: Derivative grade where ``0`` means model predictions.
            output_names: Optional output names aligned with output order.

        Returns:
            FGXplanation: Raw prediction result without locality weights.
        """
        return self._predictions_context.get_explanation(
            grade=grade,
            output_names=output_names or self._default_output_names(),
        )

    def register_locality(
        self,
        locality: Locality,
        name: str,
        aliases: list[str] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Register a locality technique in the locality context.

        Args:
            locality: Locality implementation.
            name: Primary locality name.
            aliases: Optional additional names for the same locality.
            overwrite: Whether existing names can be overwritten.

        Returns:
            None
        """
        self._locality_context.register_locality(locality=locality, name=name, aliases=aliases, overwrite=overwrite)
        self._clear_caches()

    def localities(self) -> list[str]:
        """Return registered locality aliases.

        Returns:
            list[str]: Registered locality names and aliases.
        """
        return self._locality_context.localities()

    def get_locality(self, locality_technique: str) -> Locality:
        """Return locality object by name or alias.

        Args:
            locality_technique: Locality name or alias.

        Returns:
            Locality: Resolved locality object.
        """
        return self._locality_context.get_locality(locality_technique)

    def output_names(self) -> list[str]:
        """Return output names inferred from the backing base configuration.

        Returns:
            list[str]: Output names aligned with prediction output order.
        """
        names = self._default_output_names()
        if names is not None:
            return names

        n_outputs = len(self._predictions_context.get_predictions(grade=0))
        if n_outputs == 1:
            return ["prediction"]
        return [f"output_{idx}" for idx in range(n_outputs)]

    def is_classification_context(self) -> bool:
        """Return whether this context is backed by a classification base configuration.

        Returns:
            bool: ``True`` when the base configuration exposes class labels.
        """
        return callable(getattr(self._configuration.base, "classes", None))

    def is_regression_context(self) -> bool:
        """Return whether this context is backed by a regression base configuration.

        Returns:
            bool: ``True`` when the context is not classification-oriented.
        """
        return not self.is_classification_context()

    def classes(self) -> list[str]:
        """Return ordered class labels for classification contexts.

        Class order matches explanation output order.

        Returns:
            list[str]: Class labels in explanation/output order.

        Raises:
            ValueError: If the context is regression-oriented.
        """
        names = self._default_output_names()
        if names is None:
            raise ValueError("classes() is only available for classification contexts.")
        return list(names)

    def study_feature_configuration(self, feature: str) -> FeatureConfiguration:
        """Return configuration for one configured study feature.

        Args:
            feature: Study-feature name.

        Returns:
            FeatureConfiguration: Matching study-feature configuration.

        Raises:
            KeyError: If the feature is not configured as study feature.
        """
        for configured_feature in self._configuration.study_features:
            if configured_feature.study_feature == feature:
                return configured_feature
        raise KeyError(f"Study feature '{feature}' is not configured in this context.")

    def study_feature_values(self, feature: str, source: str = "grid") -> np.ndarray:
        """Return study-feature values from grid definition or real dataset.

        Args:
            feature: Study-feature name.
            source: ``\"grid\"`` to return configured grid values, ``\"data\"`` for dataset values.

        Returns:
            np.ndarray: Feature values from the requested source.

        Raises:
            ValueError: If ``source`` is not one of ``\"grid\"`` or ``\"data\"``.
        """
        if source == "grid":
            return np.asarray(self.study_feature_configuration(feature).feature_values)
        if source == "data":
            return np.asarray(self._configuration.base.df_X[feature].to_numpy())
        raise ValueError("source must be either 'grid' or 'data'.")

    def marginal_division(self, feature: str, locality_technique: str = "marginal") -> MarginalDivision | None:
        """Return marginal-division object for a numeric study feature when available.

        Args:
            feature: Study-feature name.
            locality_technique: Locality name or alias, defaults to ``\"marginal\"``.

        Returns:
            MarginalDivision | None: Marginal division for ``feature`` or ``None`` if unavailable.
        """
        feature_configuration = self.study_feature_configuration(feature)
        if feature_configuration.is_categorical():
            return None

        feature_names = self._configuration.features_to_study()
        feature_index = feature_names.index(feature)
        locality = self.get_locality(locality_technique)

        if isinstance(locality, MarginalLocality):
            if feature_index != 0:
                return None
            return locality.marginal_division

        if isinstance(locality, MultidimensionalLocality):
            if feature_index >= len(locality.localities):
                return None
            feature_locality = locality.localities[feature_index]
            if isinstance(feature_locality, MarginalLocality):
                return feature_locality.marginal_division

        return None

    def marginal_bin_count(self, feature: str, locality_technique: str = "marginal") -> int | None:
        """Return default marginal bin count for a feature when available.

        Args:
            feature: Study-feature name.
            locality_technique: Locality name or alias, defaults to ``\"marginal\"``.

        Returns:
            int | None: Number of marginal bins or ``None`` if unavailable.
        """
        division = self.marginal_division(feature=feature, locality_technique=locality_technique)
        if division is None:
            return None
        return int(division.n_bins())

    def locality_weights(self, locality_technique: str = "uniform") -> StackedHyperPlanes:
        """Return sample-level locality weights over the study grid.

        Args:
            locality_technique: Locality name or alias.

        Returns:
            StackedHyperPlanes: Locality weights per sample over the grid.
        """
        return self._locality_context.get_locality_weights(locality_technique)

    @cache_method
    def predictions(self, locality_technique: str = "uniform", grade: int = 0) -> FGXplanation:
        """Return locality-aware prediction explanation for a grade.

        Args:
            locality_technique: Locality name or alias.
            grade: Derivative grade where ``0`` means model predictions.

        Returns:
            FGXplanation: Prediction outputs and locality weights.
        """
        locality = self.get_locality(locality_technique)
        return self._predictions_for_locality(locality=locality, grade=grade)

    @cache_method
    def _predictions_for_locality(self, locality: Locality, grade: int) -> FGXplanation:
        """Build locality-aware prediction explanation from a resolved locality.

        Args:
            locality: Resolved locality object.
            grade: Derivative grade where ``0`` means model predictions.

        Returns:
            FGXplanation: Prediction outputs and locality weights.
        """
        grade_predictions = self._predictions_context.get_predictions(grade=grade)
        weights = self._locality_context.get_locality_weights_for(locality)
        return FGXplanation.from_stacked(
            stacked_outputs=grade_predictions,
            output_names=self._default_output_names(),
            grade=grade,
            locality_weights=weights,
            locality_technique=None,
        )

    @cache_method
    def effects(self, locality_technique: str = "uniform", grade: int = 0) -> FGXplanation:
        """Return derivative-grade locality-aware effects.

        Args:
            locality_technique: Locality name or alias.
            grade: Base derivative grade. Returned effects use ``grade + 1``.

        Returns:
            FGXplanation: Effect outputs and locality weights.
        """
        return self.predictions(locality_technique=locality_technique, grade=grade + 1)

    @cache_method
    def accumulated(
        self,
        reference_point: np.ndarray | float | int,
        locality_technique: str = "uniform",
    ) -> FGXplanation:
        """Return accumulated explanation centered at a reference point.

        Args:
            reference_point: Reference point values for study features.
            locality_technique: Locality name or alias.

        Returns:
            FGXplanation: Centered outputs with combined locality weights.

        Raises:
            ValueError: If reference point dimension mismatches study-feature count.
        """
        locality = self._locality_context.get_locality(locality_technique)
        base_weights = self._locality_context.get_locality_weights_for(locality)
        predictions = self._predictions_context.get_predictions(grade=0)

        features = self._configuration.features_to_study()
        sample_values = self._configuration.base.df_X[features].to_numpy()

        reference_array = np.asarray(reference_point)
        if len(features) == 1 and reference_array.ndim == 0:
            reference_array = np.asarray([reference_array.item()])
        reference_array = reference_array.reshape(-1)
        if len(reference_array) != len(features):
            raise ValueError(
                "reference_point dimension does not match number of study features. "
                f"Expected {len(features)}, got {len(reference_array)}."
            )

        sample_reference_weights = np.asarray(
            [locality(sample, reference_array) for sample in sample_values],
            dtype=float,
        )
        if np.allclose(sample_reference_weights.sum(), 0.0):
            sample_reference_weights = np.ones_like(sample_reference_weights)

        combined_weight_targets = [
            np.asarray(base_weights.targets[idx], dtype=float) * sample_reference_weights[idx]
            for idx in range(base_weights.n_planes())
        ]
        combined_weights = StackedHyperPlanes(
            base=base_weights.base,
            targets=combined_weight_targets,
            plane_names=base_weights.plane_names,
        )

        reference_predictions = self._configuration.predict_with_modifications(reference_array)
        centered_outputs: list[StackedHyperPlanes] = []
        for output_idx, stacked_output in enumerate(predictions):
            centered_targets = []
            for sample_idx, sample_target in enumerate(stacked_output.targets):
                centered_targets.append(
                    np.asarray(sample_target, dtype=float) - reference_predictions[output_idx][sample_idx]
                )
            centered_outputs.append(
                StackedHyperPlanes(
                    base=stacked_output.base,
                    targets=centered_targets,
                    plane_names=stacked_output.plane_names,
                )
            )

        return FGXplanation.from_stacked(
            stacked_outputs=centered_outputs,
            output_names=self._default_output_names(),
            grade=0,
            locality_weights=combined_weights,
            locality_technique=locality_technique,
        )

    def _default_output_names(self) -> list[str] | None:
        """Return default output names inferred from base configuration.

        Returns:
            list[str] | None: Class names for classifiers, otherwise ``None``.
        """
        classes_method = getattr(self._configuration.base, "classes", None)
        if callable(classes_method):
            class_values = classes_method()
            return [str(value) for value in class_values]
        return None

    def _clear_caches(self) -> None:
        """Clear memoized explainer outputs after locality registry changes.

        Returns:
            None
        """
        clear_predictions = getattr(self.predictions, "cache_clear", None)
        clear_predictions_for_locality = getattr(self._predictions_for_locality, "cache_clear", None)
        clear_effects = getattr(self.effects, "cache_clear", None)
        clear_accumulated = getattr(self.accumulated, "cache_clear", None)
        if callable(clear_predictions):
            clear_predictions(self)
        if callable(clear_predictions_for_locality):
            clear_predictions_for_locality(self)
        if callable(clear_effects):
            clear_effects(self)
        if callable(clear_accumulated):
            clear_accumulated(self)
