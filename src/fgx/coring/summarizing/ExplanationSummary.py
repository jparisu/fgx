"""Aggregate an FGXplanation into plottable series for one study feature."""

from __future__ import annotations

import numpy as np

from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.summarizing._shared import Band, Curve, FeatureKind, ICEBundle

_DATASET_AXIS_KEY = "dataset_index"


class ExplanationSummary:
    """Locality-weighted summary of one ``FGXplanation`` along a study feature.

    Owns every aggregation used by the plotting layers (weighted PDP mean,
    per-instance ICE curves, uncertainty band). It is backend-agnostic and never
    imports any plotting backend.
    """

    def __init__(
        self,
        explanation: FGXplanation,
        study_feature: str,
        class_selector: str | int | None = None,
        feature_kind: FeatureKind | None = None,
    ) -> None:
        """Build the summary.

        Args:
            explanation: The explanation to summarize. Its grid must be
                ``[<study_feature>, dataset_index]`` (a single study-feature
                axis plus the dataset axis).
            study_feature: Name of the study feature to place on the x axis.
            class_selector: For classification explanations, the class to
                summarize; defaults to the first class. Ignored for regression.
            feature_kind: Optional explicit feature kind; inferred from the
                axis dtype when omitted.

        Raises:
            ValueError: If the grid has no dataset axis, if the study feature is
                not a grid axis, or if more than one study-feature axis is
                present (multi-feature summaries are out of scope).
        """
        grid = explanation.predictions.grid()
        keys = grid.keys()
        if _DATASET_AXIS_KEY not in keys:
            raise ValueError("explanation grid must contain a 'dataset_index' axis")
        non_dataset_keys = [key for key in keys if key != _DATASET_AXIS_KEY]
        if study_feature not in non_dataset_keys:
            raise ValueError(f"study feature {study_feature!r} is not a grid axis")
        if len(non_dataset_keys) != 1:
            raise ValueError(
                "ExplanationSummary supports a single study-feature axis; "
                f"got study features {non_dataset_keys!r}"
            )

        selected = self._select_class(explanation, class_selector)
        feature_axis = keys.index(study_feature)
        dataset_axis = keys.index(_DATASET_AXIS_KEY)

        self.study_feature = study_feature
        self._x = np.asarray(grid[study_feature])
        self._predictions = _as_feature_by_dataset(
            selected.predictions._values, feature_axis, dataset_axis
        )
        self._weights = _as_feature_by_dataset(
            selected.localities._values, feature_axis, dataset_axis
        )
        self._feature_kind = feature_kind or _infer_feature_kind(self._x)

    # ------------------------------------------------------------------
    # Descriptors
    # ------------------------------------------------------------------

    def feature_values(self) -> np.ndarray:
        """Return the study-feature values used as the x axis."""
        return self._x

    def feature_kind(self) -> FeatureKind:
        """Return whether the study feature is numerical or categorical."""
        return self._feature_kind

    # ------------------------------------------------------------------
    # Derived series
    # ------------------------------------------------------------------

    def pdp_curve(self) -> Curve:
        """Return the locality-weighted mean prediction per study-feature value."""
        return Curve(x=self._x, y=self._weighted_mean())

    def ice_curves(self) -> ICEBundle:
        """Return per-instance prediction curves and their normalized weights."""
        curves = self._predictions.T  # shape (n_instances, n_feature_values)
        weights = self._weights.T
        max_weight = float(np.max(weights)) if weights.size else 0.0
        normalized = weights / max_weight if max_weight > 0.0 else np.zeros_like(weights)
        return ICEBundle(x=self._x, curves=curves, weights=normalized)

    def reliability(self) -> np.ndarray:
        """Return a per-x reliability in ``[0, 1]`` from the locality mass.

        This is the normalization factor ``K_{x_S} = sum_i K(x_S, x_S^{(i)})``
        (the summed locality weights at each study-feature value), scaled by its
        maximum. Higher values mark better-supported, more reliable regions.
        """
        mass = np.sum(self._weights, axis=1)
        peak = float(np.max(mass)) if mass.size else 0.0
        return mass / peak if peak > 0.0 else np.zeros_like(mass)

    def band(self, mode: str = "std", k: float = 1.0) -> Band:
        """Return an uncertainty envelope around the PDP curve.

        Args:
            mode: ``"std"`` for a locality-weighted standard-deviation band
                (default) or ``"minmax"`` for the per-x min/max of the ICE
                curves.
            k: Multiplier applied to the standard deviation (e.g. ``2`` for a
                two-sigma band). Ignored for ``"minmax"``.

        Raises:
            ValueError: If ``mode`` is not a supported band mode.
        """
        mean = self._weighted_mean()
        if mode == "std":
            std = self._weighted_std(mean)
            return Band(x=self._x, lower=mean - k * std, upper=mean + k * std)
        if mode == "minmax":
            return Band(
                x=self._x,
                lower=np.min(self._predictions, axis=1),
                upper=np.max(self._predictions, axis=1),
            )
        raise ValueError(f"Unsupported band mode: {mode!r}")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _weighted_mean(self) -> np.ndarray:
        weight_sums = np.sum(self._weights, axis=1)
        weighted = np.sum(self._predictions * self._weights, axis=1)
        safe = np.where(weight_sums > 0.0, weight_sums, 1.0)
        plain = np.mean(self._predictions, axis=1)
        return np.where(weight_sums > 0.0, weighted / safe, plain)

    def _weighted_std(self, mean: np.ndarray) -> np.ndarray:
        weight_sums = np.sum(self._weights, axis=1)
        safe = np.where(weight_sums > 0.0, weight_sums, 1.0)
        deviations = (self._predictions - mean[:, np.newaxis]) ** 2
        variance = np.sum(deviations * self._weights, axis=1) / safe
        return np.sqrt(np.clip(variance, 0.0, None))

    @staticmethod
    def _select_class(explanation: FGXplanation, class_selector: str | int | None) -> FGXplanation:
        sample = explanation.predictions._values.flat[0]
        if not isinstance(sample, dict):
            return explanation
        selector = class_selector if class_selector is not None else next(iter(sample))
        return explanation.for_class(selector)


def _as_feature_by_dataset(values: np.ndarray, feature_axis: int, dataset_axis: int) -> np.ndarray:
    """Return values as a ``(n_feature_values, n_instances)`` float matrix."""
    moved = np.moveaxis(np.asarray(values), (feature_axis, dataset_axis), (0, 1))
    return np.asarray(moved, dtype=float)


def _infer_feature_kind(feature_values: np.ndarray) -> FeatureKind:
    """Infer numerical vs categorical from the axis dtype."""
    if np.issubdtype(feature_values.dtype, np.number):
        return FeatureKind.NUMERICAL
    return FeatureKind.CATEGORICAL
