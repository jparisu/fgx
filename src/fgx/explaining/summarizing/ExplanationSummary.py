"""Locality-weighted statistics of an FGXplanation over any number of study features."""

from __future__ import annotations

import numpy as np

from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.PredictionHyperPlane import PredictionHyperPlane
from fgx.explaining.summarizing._shared import DATASET_AXIS_KEY, default_class
from fgx.mathing.dataholding import Grid, HyperPlane


class ExplanationSummary:
    """Locality-weighted summary of one ``FGXplanation``, over all its study features.

    Owns every aggregation over the dataset axis that the plots use (weighted
    PDP mean, ICE predictions and weights, uncertainty band, normalization
    factor). It works with any number of study features and returns
    :class:`~fgx.mathing.dataholding.HyperPlane` objects: over the *study
    grid* (the explanation grid without its ``dataset_index`` axis) for the
    statistics, over the explanation grid for the per-instance (ICE) values.
    Every study-grid result shares one :class:`~fgx.mathing.dataholding.Grid`
    instance. With the ``"uniform"``, ``"marginal"`` and ``"kernel"``
    localities the weighted mean is the PDP (paper Eq. (2)), the m-PDP and the
    l-PDP (paper Eq. (7)). :class:`ExplanationSummary1D` is its one-feature
    view.
    """

    def __init__(self, explanation: FGXplanation, class_selector: str | int | None = None) -> None:
        """Build the summary.

        Args:
            explanation: The explanation to summarize. Its grid must be
                ``[<study features...>, dataset_index]``: one or more
                study-feature axes, then the dataset axis last.
            class_selector: For classification explanations, the class to
                summarize; by default the second class of a binary
                classifier (its positive class), the first class otherwise.
                Ignored for regression.

        Raises:
            ValueError: If the last grid axis is not ``dataset_index``, or the
                grid has no study-feature axis.
        """
        keys = explanation.predictions.grid().keys()
        if keys[-1] != DATASET_AXIS_KEY:
            raise ValueError(
                f"the last axis of the explanation grid must be {DATASET_AXIS_KEY!r}; "
                f"got axes {list(keys)!r}"
            )
        if len(keys) == 1:
            raise ValueError("the explanation grid has no study-feature axis")

        selected = self._select_class(explanation, class_selector)
        self._explanation_grid = explanation.predictions.grid()
        self._normalization = selected.normalization_factor()
        self._predictions = np.asarray(selected.predictions._values, dtype=float)
        self._weights = np.asarray(selected.weights._values, dtype=float)

    def grid(self) -> Grid:
        """Return the study grid: the explanation grid without ``dataset_index``.

        Returns:
            The grid shared by every study-grid result of this summary.
        """
        return self._normalization.grid()

    def pdp(self) -> HyperPlane:
        """Return the locality-weighted mean prediction at every study-grid point.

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
            A hyperplane over :meth:`grid`.
        """
        return HyperPlane(self.grid(), self._weighted_mean())

    def ice(self) -> HyperPlane:
        """Return the ICE predictions of the selected class.

        Returns:
            A float hyperplane over the explanation grid: cell ``(x_S, i)``
            holds ``f(x_S, x_C^(i))``.
        """
        return HyperPlane(self._explanation_grid, self._predictions)

    def ice_weights(self) -> HyperPlane:
        """Return the locality weights of the ICE predictions, scaled to ``[0, 1]``.

        Returns:
            A hyperplane over the explanation grid: the weights
            ``K(x_S, x_S^(i))`` divided by their largest finite value (all zero
            when no weight is positive).
        """
        max_weight = _finite_max(self._weights)
        if max_weight > 0.0:
            normalized = self._weights / max_weight
        else:
            normalized = np.zeros_like(self._weights)
        return HyperPlane(self._explanation_grid, normalized)

    def normalization_factor(self) -> HyperPlane:
        """Return the absolute normalization factor ``K_{x_S}`` at every study-grid point.

        ``K_{x_S} = sum_i K(x_S, x_S^(i))`` is the summed locality weight at
        each ``x_S``, the denominator of the l-PDP (paper Eq. (7)); see
        :meth:`FGXplanation.normalization_factor`. With the built-in
        ``"kernel"`` locality it is in the paper's units,
        ``K_{x_S} ~= N p(x_S)``.

        Returns:
            A float hyperplane over :meth:`grid`.
        """
        return self._normalization

    def reliability(self) -> HyperPlane:
        """Return a reliability in ``[0, 1]`` from the locality mass.

        This is the normalization factor ``K_{x_S}`` of
        :meth:`normalization_factor` divided by its largest finite value.
        Higher values mark better-supported, more reliable regions.

        Returns:
            A float hyperplane over :meth:`grid` (all zero when no weight is
            positive).
        """
        mass = self._mass()
        peak = _finite_max(mass)
        reliability = mass / peak if peak > 0.0 else np.zeros_like(mass)
        return HyperPlane(self.grid(), reliability)

    def band(self, mode: str = "std", k: float = 1.0) -> tuple[HyperPlane, HyperPlane]:
        """Return an uncertainty envelope around the PDP at every study-grid point.

        In ``"std"`` mode the band is ``mean +- k * std`` with the
        locality-weighted standard deviation of the ICE predictions::

            std(x_S)^2 = sum_i K(x_S, x_S^(i)) (f(x_S, x_C^(i)) - mean(x_S))^2 / K_{x_S}

        (the paper's one- and two-standard-deviation areas for ``k = 1, 2``).
        In ``"minmax"`` mode it spans the smallest and largest ICE prediction
        among the instances with a positive weight. Both are NaN where no
        instance has a positive weight.

        Args:
            mode: ``"std"`` for a locality-weighted standard-deviation band
                (default) or ``"minmax"`` for the min/max of the weighted ICE
                predictions.
            k: Multiplier applied to the standard deviation (e.g. ``2`` for a
                two-sigma band). Ignored for ``"minmax"``.

        Returns:
            The lower and upper envelopes, two hyperplanes over :meth:`grid`.

        Raises:
            ValueError: If ``mode`` is not a supported band mode.
        """
        if mode == "std":
            mean = self._weighted_mean()
            std = self._weighted_std(mean)
            return HyperPlane(self.grid(), mean - k * std), HyperPlane(self.grid(), mean + k * std)
        if mode == "minmax":
            supported = self._weights > 0.0
            has_support = np.any(supported, axis=-1)
            lower = np.min(np.where(supported, self._predictions, np.inf), axis=-1)
            upper = np.max(np.where(supported, self._predictions, -np.inf), axis=-1)
            return (
                HyperPlane(self.grid(), np.where(has_support, lower, np.nan)),
                HyperPlane(self.grid(), np.where(has_support, upper, np.nan)),
            )
        raise ValueError(f"Unsupported band mode: {mode!r}")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _mass(self) -> np.ndarray:
        """Return the values of :meth:`normalization_factor` as a float array."""
        return np.asarray(self._normalization._values, dtype=float)

    def _weighted_mean(self) -> np.ndarray:
        """Return the locality-weighted mean (NaN where the weights sum to 0)."""
        weight_sums = self._mass()
        weighted = np.sum(self._weighted(self._predictions), axis=-1)
        supported = weight_sums > 0.0
        safe = np.where(supported, weight_sums, 1.0)
        return np.where(supported, weighted / safe, np.nan)

    def _weighted_std(self, mean: np.ndarray) -> np.ndarray:
        """Return the locality-weighted standard deviation (NaN where unsupported)."""
        weight_sums = self._mass()
        supported = weight_sums > 0.0
        safe = np.where(supported, weight_sums, 1.0)
        centered = np.where(supported, mean, 0.0)
        deviations = (self._predictions - centered[..., np.newaxis]) ** 2
        variance = np.sum(self._weighted(deviations), axis=-1) / safe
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
        selector = class_selector if class_selector is not None else default_class(class_names)
        return explanation.for_class(selector)


def _finite_max(values: np.ndarray) -> float:
    """Return the largest finite value of ``values`` (``0.0`` when there is none)."""
    finite = values[np.isfinite(values)]
    return float(np.max(finite)) if finite.size else 0.0
