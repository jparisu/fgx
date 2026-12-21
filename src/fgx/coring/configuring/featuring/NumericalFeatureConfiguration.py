"""Numerical feature configuration helpers."""
# mypy: disable-error-code=override

from __future__ import annotations

from collections.abc import Hashable
from numbers import Integral

import numpy as np
from numpy import ndarray
from pandas import DataFrame
from pandas.api.types import is_numeric_dtype

from fgx.coring.configuring._shared import column_label
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.mathing.localiting.marginalizing import BinLimits

_DEFAULT_N_POINTS = 100


class NumericalFeatureConfiguration(FeatureConfiguration):
    """Feature configuration for numerical study features.

    The candidate values are the grid of ``x_S`` values at which PDP, ICE,
    m-PDP and l-PDP are evaluated. The default constructor
    (:meth:`from_default`) uses ``100`` evenly spaced values over the observed
    range of the feature, as in the paper figures.

    How close two values are (a kernel, bins, a period for a cyclic feature)
    is not part of the feature: it is set by the localities of the
    :class:`~fgx.coring.configuring.ExplanationConfiguration`.
    """

    def __init__(self, study_feature: str, feature_values: ndarray) -> None:
        """Initialize the numerical feature configuration.

        Args:
            study_feature: Name of the feature to study.
            feature_values: One-dimensional array of finite real candidate
                values (the grid of ``x_S`` values).

        Raises:
            ValueError: If ``study_feature`` is empty or ``feature_values`` is
                not a non-empty one-dimensional array of finite real numbers.
        """
        super().__init__(study_feature, _numeric_values(feature_values))

    @classmethod
    def from_default(
        cls,
        dataset: DataFrame,
        feature: str,
        n_points: int | None = None,
        n_bins: int | None = None,
    ) -> NumericalFeatureConfiguration:
        """Build a numerical configuration from the observed feature values.

        By default the candidate values are ``n_points`` (``100`` when
        omitted) evenly spaced values from the minimum to the maximum of the
        feature column, ``numpy.linspace(min, max, n_points)``; a constant
        column yields its single value. Alternatively, ``n_bins`` uses the
        midpoints of ``n_bins`` equal-width bins. At most one of ``n_points``
        and ``n_bins`` may be given.

        Args:
            dataset: Reference dataset containing the numerical feature.
            feature: Name of the feature column to study. A column with a
                non-string label, such as the ``0`` of ``DataFrame(array)``,
                is named by its string, ``"0"`` (the label itself also works).
            n_points: Number of evenly spaced grid values (at least ``2``).
            n_bins: Number of equal-width bins whose midpoints become the
                grid values.

        Returns:
            The numerical feature configuration.

        Raises:
            TypeError: If ``n_points`` is not an integer.
            ValueError: If the feature is missing from the dataset, names
                more than one column, is not numeric, contains NaN values, if
                both ``n_points`` and ``n_bins`` are given, or if
                ``n_points < 2``.
        """
        name = str(feature)
        label = _validate_feature_column(dataset=dataset, feature=name)
        if n_points is not None and n_bins is not None:
            raise ValueError("Provide at most one of n_points and n_bins")

        observed_min = float(dataset[label].min())
        observed_max = float(dataset[label].max())
        if n_bins is not None:
            feature_data = dataset[[label]].to_numpy(dtype=float)
            limits = BinLimits.from_bins(feature_data, n_bins=n_bins).limits[0]
            values = np.clip(_midpoints_from_limits(limits), observed_min, observed_max)
        else:
            count = _DEFAULT_N_POINTS if n_points is None else _validate_n_points(n_points)
            if observed_min == observed_max:
                values = np.array([observed_min], dtype=float)
            else:
                values = np.linspace(observed_min, observed_max, count, dtype=float)

        return cls(study_feature=name, feature_values=values)


def _numeric_values(feature_values: ndarray) -> np.ndarray:
    """Return ``feature_values`` as a finite real array, keeping integer dtypes."""
    values = np.asarray(feature_values)
    if values.dtype == object:
        try:
            values = values.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("feature_values must contain real numbers") from error
    if values.dtype == bool or not np.issubdtype(values.dtype, np.number):
        raise ValueError("feature_values must contain real numbers")
    if np.issubdtype(values.dtype, np.complexfloating):
        raise ValueError("feature_values must contain real numbers")
    if values.size and not np.all(np.isfinite(values)):
        raise ValueError("feature_values must contain only finite values")
    return values


def _validate_n_points(n_points: object) -> int:
    """Return ``n_points`` as an ``int`` of at least ``2``."""
    if isinstance(n_points, bool) or not isinstance(n_points, Integral):
        raise TypeError("n_points must be an integer")
    count = int(n_points)
    if count < 2:
        raise ValueError("n_points must be at least 2")
    return count


def _validate_feature_column(dataset: DataFrame, feature: str) -> Hashable:
    """Return the column label of a numerical feature after checking its values."""
    try:
        label = column_label(dataset, feature)
    except KeyError:
        raise ValueError(f"Feature '{feature}' is missing from the dataset") from None
    column = dataset[label]
    if isinstance(column, DataFrame):
        raise ValueError(f"Feature '{feature}' names more than one dataset column")
    if column.isna().any():
        raise ValueError(f"Feature '{feature}' contains NaN values")
    if not is_numeric_dtype(column):
        raise ValueError(
            f"Feature '{feature}' is not numeric; use CategoricalFeatureConfiguration instead"
        )
    return label


def _midpoints_from_limits(limits: np.ndarray) -> np.ndarray:
    """Return the midpoint of each adjacent pair of bin limits."""
    return np.asarray((limits[:-1] + limits[1:]) / 2.0, dtype=float)
