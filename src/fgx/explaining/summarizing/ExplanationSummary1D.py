"""The one-feature view of an ExplanationSummary: the series a figure draws."""

from __future__ import annotations

from collections.abc import Hashable

import numpy as np

from fgx.coring.FGXplanation import FGXplanation
from fgx.explaining.summarizing._shared import (
    DATASET_AXIS_KEY,
    Band,
    Curve,
    FeatureKind,
    ICEBundle,
)
from fgx.explaining.summarizing.ExplanationSummary import ExplanationSummary
from fgx.mathing.dataholding import HyperPlane


class ExplanationSummary1D:
    """Summary of an explanation with a single study feature, as plottable series.

    It wraps an :class:`ExplanationSummary`, which computes every statistic,
    and reshapes its hyperplanes into the value objects of a figure: a
    :class:`Curve` for the PDP, an :class:`ICEBundle` for the ICE curves and a
    :class:`Band` for the uncertainty envelope. The study feature is the only
    study-feature axis of the explanation grid. It never imports a plotting
    backend.
    """

    def __init__(
        self,
        explanation: FGXplanation,
        class_selector: str | int | None = None,
        feature_kind: FeatureKind | None = None,
    ) -> None:
        """Build the summary.

        Args:
            explanation: The explanation to summarize. Its grid must be
                ``[<study_feature>, dataset_index]`` (a single study-feature
                axis plus the dataset axis).
            class_selector: For classification explanations, the class to
                summarize; by default the second class of a binary
                classifier (its positive class), the first class otherwise.
                Ignored for regression.
            feature_kind: Optional explicit feature kind; inferred from the
                axis dtype when omitted.

        Raises:
            ValueError: If the explanation does not have exactly one
                study-feature axis, or its grid does not end with the
                ``dataset_index`` axis.
        """
        study_features = _study_features(explanation)
        if len(study_features) != 1:
            raise ValueError(
                "ExplanationSummary1D needs a single study-feature axis; "
                f"got study features {study_features!r}"
            )
        self._summary = ExplanationSummary(explanation, class_selector)
        self.study_feature: Hashable = study_features[0]
        self._x = np.asarray(self._summary.grid()[self.study_feature])
        self._feature_kind = feature_kind or _infer_feature_kind(self._x)

    def summary(self) -> ExplanationSummary:
        """Return the N-dimensional summary that computes every statistic.

        Returns:
            The wrapped :class:`ExplanationSummary`.
        """
        return self._summary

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

    def pdp_curve(self) -> Curve:
        """Return the locality-weighted mean prediction per study-feature value.

        See :meth:`ExplanationSummary.pdp`: the PDP, m-PDP or l-PDP
        depending on the locality, NaN where ``K_{x_S} = 0``.

        Returns:
            The curve ``(x_S, l-PDP(x_S))``.
        """
        return Curve(x=self._x, y=_values(self._summary.pdp()))

    def ice_curves(self) -> ICEBundle:
        """Return per-instance prediction curves and their normalized weights.

        Returns:
            The ICE curves ``f(x_S, x_C^(i))`` (one row per instance) with their
            locality weights divided by the largest weight, so they lie in
            ``[0, 1]`` (all zero when no weight is positive).
        """
        curves = _values(self._summary.ice()).T  # shape (n_instances, n_feature_values)
        weights = _values(self._summary.ice_weights()).T
        return ICEBundle(x=self._x, curves=curves, weights=weights)

    def normalization_factor(self) -> np.ndarray:
        """Return the absolute normalization factor ``K_{x_S}`` per study-feature value.

        See :meth:`ExplanationSummary.normalization_factor`.

        Returns:
            Float array with one value per study-feature value.
        """
        return _values(self._summary.normalization_factor())

    def reliability(self) -> np.ndarray:
        """Return a per-x reliability in ``[0, 1]`` from the locality mass.

        See :meth:`ExplanationSummary.reliability`.

        Returns:
            Float array with one value per study-feature value (all zero when
            no weight is positive).
        """
        return _values(self._summary.reliability())

    def band(self, mode: str = "std", k: float = 1.0) -> Band:
        """Return an uncertainty envelope around the PDP curve.

        See :meth:`ExplanationSummary.band` for the ``"std"`` and
        ``"minmax"`` modes.

        Args:
            mode: ``"std"`` (default) or ``"minmax"``.
            k: Multiplier applied to the standard deviation. Ignored for
                ``"minmax"``.

        Returns:
            The lower and upper envelopes.

        Raises:
            ValueError: If ``mode`` is not a supported band mode.
        """
        lower, upper = self._summary.band(mode, k)
        return Band(x=self._x, lower=_values(lower), upper=_values(upper))


def _study_features(explanation: FGXplanation) -> list[Hashable]:
    """Return the grid axes of ``explanation`` other than the dataset axis."""
    return [key for key in explanation.predictions.grid().keys() if key != DATASET_AXIS_KEY]


def _infer_feature_kind(feature_values: np.ndarray) -> FeatureKind:
    """Infer numerical vs categorical from the axis dtype."""
    if np.issubdtype(feature_values.dtype, np.number):
        return FeatureKind.NUMERICAL
    return FeatureKind.CATEGORICAL


def _values(plane: HyperPlane) -> np.ndarray:
    """Return the values of a one-axis hyperplane as a float array."""
    return np.asarray(plane._values, dtype=float)
