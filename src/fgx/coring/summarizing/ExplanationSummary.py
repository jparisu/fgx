"""Aggregate an FGXplanation into plottable series for one study feature."""

from __future__ import annotations

import numpy as np

from fgx.coring.configuring.PredictionHyperPlane import PredictionHyperPlane
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.summarizing._shared import Band, Curve, FeatureKind, ICEBundle

_DATASET_AXIS_KEY = "dataset_index"


class ExplanationSummary:
    """Locality-weighted summary of one ``FGXplanation`` along a study feature.

    Owns every aggregation used by the plotting layers (weighted PDP mean,
    per-instance ICE curves, uncertainty band, normalization factor). It is
    backend-agnostic and never imports any plotting backend. With the
    ``"uniform"``, ``"marginal"`` and ``"kernel"`` localities the weighted mean
    is the PDP (paper Eq. (2)), the m-PDP and the l-PDP (paper Eq. (7)).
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
        """Return the study-feature values used as the x axis.

        Returns:
            The grid values ``x_S`` of the study feature.
        """
        return self._x

    def feature_kind(self) -> FeatureKind:
        """Return whether the study feature is numerical or categorical.

        Returns:
            The explicit kind given at construction, or the kind inferred from
            the axis dtype.
        """
        return self._feature_kind

    # ------------------------------------------------------------------
    # Derived series
    # ------------------------------------------------------------------

    def pdp_curve(self) -> Curve:
        """Return the locality-weighted mean prediction per study-feature value.

        This is the l-PDP estimator of paper Eq. (7)::

            l-PDP(x_S) = sum_i f(x_S, x_C^(i)) K(x_S, x_S^(i)) / K_{x_S}

        with ``K_{x_S} = sum_i K(x_S, x_S^(i))`` (:meth:`normalization_factor`).
        With the ``"uniform"`` locality it is the PDP (paper Eq. (2)); with the
        ``"marginal"`` locality it is the m-PDP (mean over the instances in the
        bin of ``x_S``); for classification it is the per-class l-PDP of paper
        Eq. (8), whose classes sum to 1. Where ``K_{x_S} = 0`` (no instance
        supports ``x_S``) the value is NaN, a gap. A NaN prediction only makes
        the values NaN where its instance has weight.

        Returns:
            The curve ``(x_S, l-PDP(x_S))``.
        """
        return Curve(x=self._x, y=self._weighted_mean())

    def ice_curves(self) -> ICEBundle:
        """Return per-instance prediction curves and their normalized weights.

        Returns:
            The ICE curves ``f(x_S, x_C^(i))`` (one per instance) with their
            locality weights divided by the largest weight, so they lie in
            ``[0, 1]`` (all zero when no weight is positive).
        """
        curves = self._predictions.T  # shape (n_instances, n_feature_values)
        weights = self._weights.T
        max_weight = _finite_max(weights)
        normalized = weights / max_weight if max_weight > 0.0 else np.zeros_like(weights)
        return ICEBundle(x=self._x, curves=curves, weights=normalized)

    def normalization_factor(self) -> np.ndarray:
        """Return the absolute normalization factor ``K_{x_S}`` per study-feature value.

        ``K_{x_S} = sum_i K(x_S, x_S^(i))`` is the summed locality weight at
        each ``x_S``, the denominator of the l-PDP (paper Eq. (7)). With the
        built-in ``"kernel"`` locality it is in the paper's units,
        ``K_{x_S} ~= N p(x_S)``.

        Returns:
            Float array with one value per study-feature value.
        """
        return np.sum(self._weights, axis=1)

    def reliability(self) -> np.ndarray:
        """Return a per-x reliability in ``[0, 1]`` from the locality mass.

        This is the normalization factor ``K_{x_S}`` of
        :meth:`normalization_factor` divided by its largest finite value.
        Higher values mark better-supported, more reliable regions.

        Returns:
            Float array with one value per study-feature value (all zero when
            no weight is positive).
        """
        mass = self.normalization_factor()
        peak = _finite_max(mass)
        return mass / peak if peak > 0.0 else np.zeros_like(mass)

    def band(self, mode: str = "std", k: float = 1.0) -> Band:
        """Return an uncertainty envelope around the PDP curve.

        In ``"std"`` mode the band is ``mean +- k * std`` with the
        locality-weighted standard deviation of the ICE predictions::

            std(x_S)^2 = sum_i K(x_S, x_S^(i)) (f(x_S, x_C^(i)) - mean(x_S))^2 / K_{x_S}

        (the paper's one- and two-standard-deviation areas for ``k = 1, 2``).
        In ``"minmax"`` mode it spans the smallest and largest ICE prediction
        among the instances with a positive weight. Both are NaN where no
        instance has a positive weight.

        Args:
            mode: ``"std"`` for a locality-weighted standard-deviation band
                (default) or ``"minmax"`` for the per-x min/max of the
                weighted ICE curves.
            k: Multiplier applied to the standard deviation (e.g. ``2`` for a
                two-sigma band). Ignored for ``"minmax"``.

        Returns:
            The lower and upper envelopes.

        Raises:
            ValueError: If ``mode`` is not a supported band mode.
        """
        if mode == "std":
            mean = self._weighted_mean()
            std = self._weighted_std(mean)
            return Band(x=self._x, lower=mean - k * std, upper=mean + k * std)
        if mode == "minmax":
            supported = self._weights > 0.0
            has_support = np.any(supported, axis=1)
            lower = np.min(np.where(supported, self._predictions, np.inf), axis=1)
            upper = np.max(np.where(supported, self._predictions, -np.inf), axis=1)
            return Band(
                x=self._x,
                lower=np.where(has_support, lower, np.nan),
                upper=np.where(has_support, upper, np.nan),
            )
        raise ValueError(f"Unsupported band mode: {mode!r}")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _weighted_mean(self) -> np.ndarray:
        """Return the locality-weighted mean (NaN where the weights sum to 0)."""
        weight_sums = np.sum(self._weights, axis=1)
        weighted = np.sum(self._weighted(self._predictions), axis=1)
        supported = weight_sums > 0.0
        safe = np.where(supported, weight_sums, 1.0)
        return np.where(supported, weighted / safe, np.nan)

    def _weighted_std(self, mean: np.ndarray) -> np.ndarray:
        """Return the locality-weighted standard deviation (NaN where unsupported)."""
        weight_sums = np.sum(self._weights, axis=1)
        supported = weight_sums > 0.0
        safe = np.where(supported, weight_sums, 1.0)
        centered = np.where(supported, mean, 0.0)
        deviations = (self._predictions - centered[:, np.newaxis]) ** 2
        variance = np.sum(self._weighted(deviations), axis=1) / safe
        return np.where(supported, np.sqrt(np.clip(variance, 0.0, None)), np.nan)

    def _weighted(self, values: np.ndarray) -> np.ndarray:
        """Return ``values * weights``, with 0 wherever the weight is 0.

        A row without weight at ``x_S`` then does not count there, even when
        its value is NaN or infinite.
        """
        weighted: np.ndarray = np.where(self._weights != 0.0, values, 0.0) * self._weights
        return weighted

    @staticmethod
    def _select_class(explanation: FGXplanation, class_selector: str | int | None) -> FGXplanation:
        """Return the explanation restricted to the selected class."""
        predictions = explanation.predictions
        if isinstance(predictions, PredictionHyperPlane):
            class_names = predictions.class_names()
        else:
            sample = predictions._values.flat[0]
            if not isinstance(sample, dict):
                return explanation
            class_names = list(sample)
        selector = class_selector if class_selector is not None else class_names[0]
        return explanation.for_class(selector)


def _finite_max(values: np.ndarray) -> float:
    """Return the largest finite value of ``values`` (``0.0`` when there is none)."""
    finite = values[np.isfinite(values)]
    return float(np.max(finite)) if finite.size else 0.0


def _as_feature_by_dataset(values: np.ndarray, feature_axis: int, dataset_axis: int) -> np.ndarray:
    """Return values as a ``(n_feature_values, n_instances)`` float matrix."""
    moved = np.moveaxis(np.asarray(values), (feature_axis, dataset_axis), (0, 1))
    return np.asarray(moved, dtype=float)


def _infer_feature_kind(feature_values: np.ndarray) -> FeatureKind:
    """Infer numerical vs categorical from the axis dtype."""
    if np.issubdtype(feature_values.dtype, np.number):
        return FeatureKind.NUMERICAL
    return FeatureKind.CATEGORICAL
