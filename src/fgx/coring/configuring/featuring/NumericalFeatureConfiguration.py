"""Numerical feature configuration helpers."""
# mypy: disable-error-code=override

from __future__ import annotations

from collections.abc import Hashable
from numbers import Integral, Real
from typing import ClassVar

import numpy as np
from numpy import ndarray
from pandas import DataFrame
from pandas.api.types import is_numeric_dtype

from fgx.coring.configuring._shared import column_label
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality

_DEFAULT_N_POINTS = 100


class NumericalFeatureConfiguration(FeatureConfiguration):
    """Feature configuration for numerical study features.

    The candidate values are the grid of ``x_S`` values at which PDP, ICE,
    m-PDP and l-PDP are evaluated. The default constructor
    (:meth:`from_default`) uses ``100`` evenly spaced values over the observed
    range of the feature, as in the paper figures.

    A feature with a ``period`` is cyclic (for example a month encoded
    ``1..12`` with ``period=12``): the built-in ``"kernel"`` locality then
    measures its distance as the shortest way around the cycle, modulo the
    period (the paper's cyclic kernel).

    ``kernel`` and ``bandwidth_factor`` shape the built-in ``"kernel"``
    locality (the l-PDP weights) on this feature: ``kernel`` names its base
    kernel (one of :attr:`KERNELS`; the paper's normalized Gaussian by
    default) and ``bandwidth_factor`` multiplies the feature's Silverman width
    ``h_j`` (so ``H_jj`` by its square). The defaults give the paper's kernel.
    """

    KERNELS: ClassVar[tuple[str, ...]] = ("gaussian", "epanechnikov", "triangular", "uniform")
    """Names of the base kernels of the built-in ``"kernel"`` locality.

    ``"gaussian"`` is the paper's
    :class:`~fgx.mathing.localiting.kerneling.NormalizedGaussianKernel`;
    ``"epanechnikov"``, ``"triangular"`` and ``"uniform"`` are the
    bounded-support :class:`~fgx.mathing.localiting.kerneling.EpanechnikovKernel`,
    :class:`~fgx.mathing.localiting.kerneling.TriangularKernel` and
    :class:`~fgx.mathing.localiting.kerneling.UniformKernel`.
    """

    def __init__(
        self,
        study_feature: str,
        feature_values: ndarray,
        period: float | None = None,
        *,
        kernel: str = "gaussian",
        bandwidth_factor: float = 1.0,
    ) -> None:
        """Initialize the numerical feature configuration.

        Args:
            study_feature: Name of the feature to study.
            feature_values: One-dimensional array of finite real candidate
                values (the grid of ``x_S`` values).
            period: Period ``P`` of a cyclic feature, or ``None`` (default)
                for a linear feature.
            kernel: Base kernel of the built-in ``"kernel"`` locality, one of
                :attr:`KERNELS` (``"gaussian"`` by default).
            bandwidth_factor: Positive factor applied to the feature's
                Silverman width ``h_j`` in the built-in ``"kernel"`` locality
                (``1.0`` by default).

        Raises:
            TypeError: If ``period`` is neither ``None`` nor a real number,
                ``kernel`` is not a string, or ``bandwidth_factor`` is not a
                real number.
            ValueError: If ``study_feature`` is empty, ``feature_values`` is
                not a non-empty one-dimensional array of finite real numbers,
                ``period`` or ``bandwidth_factor`` is not positive and finite,
                or ``kernel`` is not one of :attr:`KERNELS`.
        """
        super().__init__(study_feature, _numeric_values(feature_values))
        self._period = _validate_period(period)
        self._kernel = _validate_kernel(kernel, self.KERNELS)
        self._bandwidth_factor = _validate_bandwidth_factor(bandwidth_factor)

    @property
    def period(self) -> float | None:
        """Return the period of a cyclic feature, or ``None`` when it is linear."""
        return self._period

    @property
    def kernel(self) -> str:
        """Return the name of the base kernel of the built-in ``"kernel"`` locality."""
        return self._kernel

    @property
    def bandwidth_factor(self) -> float:
        """Return the factor applied to the feature's Silverman width ``h_j``."""
        return self._bandwidth_factor

    @classmethod
    def from_default(
        cls,
        dataset: DataFrame,
        feature: str,
        n_points: int | None = None,
        n_bins: int | None = None,
        locality: MarginalLocality | None = None,
        period: float | None = None,
        *,
        kernel: str = "gaussian",
        bandwidth_factor: float = 1.0,
    ) -> NumericalFeatureConfiguration:
        """Build a numerical configuration from the observed feature values.

        By default the candidate values are ``n_points`` (``100`` when
        omitted) evenly spaced values from the minimum to the maximum of the
        feature column, ``numpy.linspace(min, max, n_points)``; a constant
        column yields its single value. Alternatively, ``n_bins`` uses the
        midpoints of ``n_bins`` equal-width bins and ``locality`` reuses the
        bin midpoints of a
        :class:`~fgx.mathing.localiting.marginalizing.MarginalLocality`. At
        most one of ``n_points``, ``n_bins`` and ``locality`` may be given.

        Args:
            dataset: Reference dataset containing the numerical feature.
            feature: Name of the feature column to study. A column with a
                non-string label, such as the ``0`` of ``DataFrame(array)``,
                is named by its string, ``"0"`` (the label itself also works).
            n_points: Number of evenly spaced grid values (at least ``2``).
            n_bins: Number of equal-width bins whose midpoints become the
                grid values.
            locality: Marginal locality whose bin midpoints for ``feature``
                become the grid values.
            period: Period of a cyclic feature (see :attr:`period`).
            kernel: Base kernel of the built-in ``"kernel"`` locality (see
                :attr:`kernel`).
            bandwidth_factor: Factor applied to the Silverman width (see
                :attr:`bandwidth_factor`).

        Returns:
            The numerical feature configuration.

        Raises:
            TypeError: If ``n_points`` is not an integer, ``period`` or
                ``bandwidth_factor`` is not a real number, or ``kernel`` is not
                a string.
            ValueError: If the feature is missing from the dataset, names
                more than one column, is not numeric, contains NaN values, if
                more than one of ``n_points``, ``n_bins`` and ``locality`` is
                given, if ``n_points < 2``, if ``period`` or
                ``bandwidth_factor`` is not positive and finite, or ``kernel``
                is unknown.
        """
        name = str(feature)
        label = _validate_feature_column(dataset=dataset, feature=name)
        given = [option is not None for option in (n_points, n_bins, locality)]
        if sum(given) > 1:
            raise ValueError("Provide at most one of n_points, n_bins and locality")

        observed_min = float(dataset[label].min())
        observed_max = float(dataset[label].max())
        if locality is not None:
            limits = _limits_from_locality(dataset=dataset, label=label, locality=locality)
            values = np.clip(_midpoints_from_limits(limits), observed_min, observed_max)
        elif n_bins is not None:
            feature_data = dataset[[label]].to_numpy(dtype=float)
            limits = BinLimits.from_bins(feature_data, n_bins=n_bins).limits[0]
            values = np.clip(_midpoints_from_limits(limits), observed_min, observed_max)
        else:
            count = _DEFAULT_N_POINTS if n_points is None else _validate_n_points(n_points)
            if observed_min == observed_max:
                values = np.array([observed_min], dtype=float)
            else:
                values = np.linspace(observed_min, observed_max, count, dtype=float)

        return cls(
            study_feature=name,
            feature_values=values,
            period=period,
            kernel=kernel,
            bandwidth_factor=bandwidth_factor,
        )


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


def _validate_period(period: object) -> float | None:
    """Return ``period`` as a positive finite float, or ``None``."""
    if period is None:
        return None
    if isinstance(period, bool) or not isinstance(period, Real):
        raise TypeError("period must be None or a real number")
    value = float(period)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("period must be positive and finite")
    return value


def _validate_kernel(kernel: object, choices: tuple[str, ...]) -> str:
    """Return ``kernel`` when it names one of the base kernels in ``choices``."""
    if not isinstance(kernel, str):
        raise TypeError(f"kernel must be a string, got {type(kernel).__name__}")
    if kernel not in choices:
        raise ValueError(f"kernel must be one of {choices}, got {kernel!r}")
    return kernel


def _validate_bandwidth_factor(factor: object) -> float:
    """Return ``factor`` as a positive finite float."""
    if isinstance(factor, bool) or not isinstance(factor, Real):
        raise TypeError("bandwidth_factor must be a real number")
    value = float(factor)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"bandwidth_factor must be positive and finite, got {value}")
    return value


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


def _limits_from_locality(
    dataset: DataFrame,
    label: Hashable,
    locality: MarginalLocality,
) -> np.ndarray:
    """Return the bin limits to reuse for the feature in column ``label``."""
    limits_per_dim = locality.bin_limits
    feature_index_result = dataset.columns.get_loc(label)
    if not isinstance(feature_index_result, int):
        raise ValueError("feature must map to a unique dataset column")
    feature_index = feature_index_result

    if len(limits_per_dim) == 1:
        return limits_per_dim[0]
    if len(limits_per_dim) == len(dataset.columns):
        return limits_per_dim[feature_index]

    raise ValueError(
        "locality bin limits must contain either one dimension or one per dataset column"
    )


def _midpoints_from_limits(limits: np.ndarray) -> np.ndarray:
    """Return the midpoint of each adjacent pair of bin limits."""
    return np.asarray((limits[:-1] + limits[1:]) / 2.0, dtype=float)
