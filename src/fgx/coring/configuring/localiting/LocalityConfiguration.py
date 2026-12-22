"""One locality and the studied features it compares."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import pi
from numbers import Real

import numpy as np
from numpy import ndarray
from pandas import DataFrame

from fgx.coring.configuring._shared import studied_points
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    FeatureConfiguration,
)
from fgx.mathing.localiting import Locality, ProductLocality, UniformLocality
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CategoricalKernel,
    CyclicKernel,
    DegeneratedKernel,
    NormalizedGaussianKernel,
)
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality

KernelFactory = Callable[[Bandwidth], DegeneratedKernel]
"""A kernel class, or any callable that builds a kernel from its bandwidth."""

DEFAULT_SMOOTHING = 0.1
"""Default Aitchison-Aitken ``lambda`` of a categorical feature (paper Eq. (10))."""

# Variance of the inner Gaussian of a categorical factor: at distance 0 the
# normalized Gaussian is (2 pi)^(-1/2) / sqrt(1 / (2 pi)) = 1, so the factor is
# exactly the Aitchison-Aitken value.
_NEUTRAL_VARIANCE = 1.0 / (2.0 * pi)


class LocalityConfiguration:
    """Store one locality and the names of the studied features it compares.

    A locality says how close two points of the studied features ``x_S`` are:
    the weight ``K(x_S, x_S^(i))`` of each instance at each grid point (paper
    Eq. (7)). An :class:`~fgx.coring.configuring.ExplanationConfiguration`
    holds one per name (``"uniform"`` for the PDP, ``"marginal"`` for the
    m-PDP, ``"kernel"`` for the l-PDP, or any other name). Its
    :attr:`study_features` must be the studied features of that
    configuration, in their order: component ``j`` of a point is the value of
    feature ``j``.

    Any :class:`~fgx.mathing.localiting.Locality` works, a custom one
    included. The class methods build the usual ones from the data and the
    feature configurations; :meth:`from_product` multiplies several.

    A configuration is immutable.
    """

    def __init__(self, study_features: Sequence[str], locality: Locality) -> None:
        """Initialize the locality configuration.

        Args:
            study_features: Names of the studied features the locality
                compares, in the order of the point components. Empty for a
                locality that compares nothing (no studied feature).
            locality: The locality.

        Raises:
            TypeError: If ``study_features`` is a single string or holds a
                non-string, or ``locality`` is not a :class:`Locality`.
            ValueError: If a name is empty or repeated, or the locality is
                defined over another number of dimensions than there are
                features.
        """
        if isinstance(study_features, str):
            raise TypeError("study_features must be a sequence of feature names, not a string")
        names = tuple(study_features)
        for name in names:
            if not isinstance(name, str):
                raise TypeError(f"study_features must hold feature names, got {name!r}")
            if name == "":
                raise ValueError("study_features must not hold an empty name")
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"study_features repeats {repeated}")
        if not isinstance(locality, Locality):
            raise TypeError(f"locality must be a Locality, got {type(locality).__name__}")
        if locality.dimension is not None and locality.dimension != len(names):
            raise ValueError(
                f"{type(locality).__name__} is defined over {locality.dimension} dimension(s), "
                f"but {len(names)} feature(s) {list(names)} are given"
            )
        self._study_features = names
        self._locality = locality

    @property
    def study_features(self) -> tuple[str, ...]:
        """Return the names of the compared studied features, in order."""
        return self._study_features

    @property
    def locality(self) -> Locality:
        """Return the locality."""
        return self._locality

    def __repr__(self) -> str:
        """Return a short description with the features and the locality type."""
        features = list(self._study_features)
        return f"LocalityConfiguration({features}, {type(self._locality).__name__})"

    # ------------------------------------------------------------------
    # Default localities
    # ------------------------------------------------------------------

    @classmethod
    def from_uniform(cls, features: Sequence[FeatureConfiguration]) -> LocalityConfiguration:
        """Build the PDP locality: every instance weighs ``1`` (paper Eq. (2)).

        Args:
            features: Studied feature configurations, in order.

        Returns:
            A :class:`~fgx.mathing.localiting.UniformLocality` over the
            features.

        Raises:
            TypeError: If a feature is not a :class:`FeatureConfiguration`.
        """
        return cls(_feature_names(features), UniformLocality())

    @classmethod
    def from_marginal(
        cls, data: DataFrame | ndarray, features: Sequence[FeatureConfiguration]
    ) -> LocalityConfiguration:
        """Build the m-PDP locality: ``1`` when an instance shares the bin of ``x_S``.

        A numerical feature uses the default bins of
        :meth:`BinLimits.from_default` on ``data``: one bin centred on each
        integer of an integer feature with at most ``25`` values, the
        univariate Silverman bins otherwise (a single row gets the bin
        ``[v - 0.5, v + 0.5]``); a categorical feature uses one bin per
        category. Dimensions multiply, so the weight is ``1`` only when the
        instance shares the bin of the grid point in every feature.

        Args:
            data: Reference dataset holding every feature column.
            features: Studied feature configurations, in order.

        Returns:
            A :class:`~fgx.mathing.localiting.marginalizing.MarginalLocality`
            over the features (a uniform locality without features).

        Raises:
            TypeError: If a feature is not a :class:`FeatureConfiguration`.
            ValueError: If a studied column is missing, has missing values or
                (numerical) infinite values.
        """
        names = _feature_names(features)
        if not names:
            return cls(names, UniformLocality())
        points = studied_points(_frame(data), features)
        numerical = _numerical_indices(features)
        numerical_limits: dict[int, ndarray] = {}
        if numerical:
            columns = points[:, numerical]
            if columns.shape[0] >= 2:
                limits = BinLimits.from_default(columns).limits
            else:
                limits = [np.array([value - 0.5, value + 0.5]) for value in columns[0]]
            numerical_limits = dict(zip(numerical, limits, strict=True))
        bin_limits: list[ndarray] = []
        for index, feature in enumerate(features):
            if isinstance(feature, CategoricalFeatureConfiguration):
                bin_limits.append(np.arange(feature.n_categories + 1, dtype=float) - 0.5)
            else:
                bin_limits.append(numerical_limits[index])
        return cls(names, MarginalLocality(bin_limits, dimension_independence="multiplication"))

    @classmethod
    def from_kernel(
        cls,
        data: DataFrame | ndarray,
        features: Sequence[FeatureConfiguration],
        kernel: KernelFactory = NormalizedGaussianKernel,
        bandwidth_factor: float = 1.0,
        periods: Mapping[str, float] | None = None,
        smoothing: float | Mapping[str, float] | None = None,
    ) -> LocalityConfiguration:
        """Build the l-PDP kernel: the product of one kernel per feature (paper Eq. (6)).

        - A numerical feature ``j`` gets ``kernel`` with the width
          ``bandwidth_factor * h_j``, where ``h_j`` is Silverman's width of
          the paper, ``(4 / ((d + 2) N))^(1 / (d + 4)) sigma_j``, with ``d``
          the number of numerical features (a constant column gets
          ``h_j = 1``). With a period in ``periods`` the kernel is wrapped in a
          :class:`~fgx.mathing.localiting.kerneling.CyclicKernel`: its
          distance takes the shortest way around the cycle.
        - A categorical feature gets the Aitchison-Aitken factor of paper
          Eq. (10) with its ``smoothing`` ``lambda``: ``1 - lambda`` for the
          same category and ``lambda / (gamma - 1)`` for another one. A
          feature with one category uses the indicator.

        With the defaults it is the paper's kernel, and the sum of its weights
        is the normalization factor ``K_{x_S} ~= N p(x_S)``.

        Args:
            data: Reference dataset holding every feature column.
            features: Studied feature configurations, in order.
            kernel: Kernel of the numerical features: a kernel class such as
                :class:`~fgx.mathing.localiting.kerneling.EpanechnikovKernel`
                (a custom subclass included), or any callable that builds a
                one-dimensional kernel from its
                :class:`~fgx.mathing.localiting.kerneling.Bandwidth`. The
                paper's normalized Gaussian by default.
            bandwidth_factor: Positive factor applied to every Silverman
                width (``H_jj`` is multiplied by its square).
            periods: Period of each cyclic numerical feature, e.g.
                ``{"mnth": 12}``.
            smoothing: Aitchison-Aitken ``lambda`` of every categorical
                feature (a number) or per feature (a mapping; the others get
                ``0.1``), in ``[0, (gamma - 1) / gamma]``. ``0.1`` when omitted.

        Returns:
            The kernel locality: the feature's kernel for one feature, a
            :class:`~fgx.mathing.localiting.ProductLocality` for several, a
            uniform locality without features.

        Raises:
            TypeError: If a feature is not a :class:`FeatureConfiguration`,
                ``kernel`` is not callable or does not build a
                :class:`DegeneratedKernel`, or a factor, period or smoothing
                is not a real number.
            ValueError: If ``bandwidth_factor``, a period or a smoothing is out
                of range, ``periods`` or ``smoothing`` names a feature that is
                not a studied numerical or categorical feature, the kernel is
                not one-dimensional, or a studied column is missing or has
                missing or infinite values.
        """
        names = _feature_names(features)
        factor = _positive("bandwidth_factor", bandwidth_factor)
        feature_periods = _periods(periods, features)
        feature_smoothing = _smoothing(smoothing, features)
        if not callable(kernel):
            raise TypeError(f"kernel must be a kernel class or callable, got {kernel!r}")
        if not names:
            return cls(names, UniformLocality())

        points = studied_points(_frame(data), features)
        numerical = _numerical_indices(features)
        widths: dict[int, float] = {}
        if numerical:
            columns = points[:, numerical]
            if columns.shape[0] >= 2:
                silverman = Bandwidth.from_silverman(columns, dimensions=len(numerical)).widths
            else:
                silverman = np.ones(len(numerical), dtype=float)
            widths = {
                index: float(width) * factor
                for index, width in zip(numerical, silverman, strict=True)
            }

        factors: list[Locality] = []
        for index, feature in enumerate(features):
            if isinstance(feature, CategoricalFeatureConfiguration):
                factors.append(_categorical_factor(feature, feature_smoothing))
                continue
            built = _build_kernel(kernel, Bandwidth.from_widths(np.array([widths[index]])), 1)
            period = feature_periods.get(feature.study_feature)
            factors.append(built if period is None else CyclicKernel(built, periods=[period]))
        locality = factors[0] if len(factors) == 1 else ProductLocality(factors)
        return cls(names, locality)

    @classmethod
    def from_covariance(
        cls,
        data: DataFrame | ndarray,
        features: Sequence[FeatureConfiguration],
        kernel: KernelFactory = NormalizedGaussianKernel,
        bandwidth_factor: float = 1.0,
    ) -> LocalityConfiguration:
        """Build one multivariate kernel with the full covariance of the features.

        The bandwidth is ``H = (bandwidth_factor * s)^2 * Sigma``, where
        ``Sigma`` is the sample covariance of the features in ``data`` and
        ``s = (4 / ((d + 2) N))^(1 / (d + 4))`` is Silverman's factor for
        ``d`` features: the diagonal of ``H`` holds the squared widths of
        :meth:`from_kernel`, and the off-diagonal entries follow the
        correlations, so the kernel stretches along correlated features.

        Only numerical features have a covariance. To add a categorical or a
        cyclic feature, build its own configuration and multiply both with
        :meth:`from_product`.

        Args:
            data: Reference dataset holding every feature column.
            features: Studied numerical feature configurations, in order.
            kernel: Kernel class, or any callable that builds a kernel of
                dimension ``d`` from its bandwidth. The normalized Gaussian by
                default.
            bandwidth_factor: Positive factor applied to the widths.

        Returns:
            The multivariate kernel locality.

        Raises:
            TypeError: If a feature is not a :class:`FeatureConfiguration`,
                ``kernel`` does not build a :class:`DegeneratedKernel`, or
                ``bandwidth_factor`` is not a real number.
            ValueError: If there is no feature, a feature is categorical,
                ``data`` has fewer than two rows, the covariance is singular
                (a constant feature, or features that are linear combinations
                of others), ``bandwidth_factor`` is not positive, or a studied
                column is missing or has missing or infinite values.
        """
        names = _feature_names(features)
        factor = _positive("bandwidth_factor", bandwidth_factor)
        if not callable(kernel):
            raise TypeError(f"kernel must be a kernel class or callable, got {kernel!r}")
        if not names:
            raise ValueError("from_covariance needs at least one feature")
        categorical = [
            feature.study_feature
            for feature in features
            if isinstance(feature, CategoricalFeatureConfiguration)
        ]
        if categorical:
            raise ValueError(
                f"from_covariance needs numerical features, but {categorical} are categorical; "
                "build their locality apart and combine both with from_product"
            )
        points = studied_points(_frame(data), features)
        count, dimension = points.shape
        if count < 2:
            raise ValueError("from_covariance needs at least two rows")
        covariance = np.atleast_2d(np.cov(points, rowvar=False, ddof=1))
        if np.min(np.linalg.eigvalsh(covariance)) <= 0.0:
            raise ValueError(
                f"the covariance of {list(names)} is singular: a feature is constant or a "
                "linear combination of the others"
            )
        scale = factor * (4.0 / ((dimension + 2) * count)) ** (1.0 / (dimension + 4))
        built = _build_kernel(kernel, Bandwidth(scale**2 * covariance), dimension)
        return cls(names, built)

    @classmethod
    def from_product(cls, configurations: Sequence[LocalityConfiguration]) -> LocalityConfiguration:
        """Multiply locality configurations over disjoint sets of features.

        The features of the product are those of the configurations, in
        order, and its locality is a
        :class:`~fgx.mathing.localiting.ProductLocality`. It mixes any
        localities, e.g. a covariance kernel on two numerical features and an
        Aitchison-Aitken factor on a categorical one.

        Args:
            configurations: Configurations to multiply, each over at least one
                feature.

        Returns:
            The product configuration.

        Raises:
            TypeError: If an entry is not a :class:`LocalityConfiguration`.
            ValueError: If ``configurations`` is empty, an entry compares no
                feature, or two entries share a feature.
        """
        entries = list(configurations)
        if not entries:
            raise ValueError("configurations must not be empty")
        for entry in entries:
            if not isinstance(entry, LocalityConfiguration):
                raise TypeError(
                    f"configurations must hold LocalityConfiguration objects, got {entry!r}"
                )
            if not entry.study_features:
                raise ValueError("every configuration of a product must compare a feature")
        names = [name for entry in entries for name in entry.study_features]
        locality = ProductLocality(
            [entry.locality for entry in entries],
            dimensions=[len(entry.study_features) for entry in entries],
        )
        return cls(names, locality)


def _feature_names(features: Sequence[FeatureConfiguration]) -> list[str]:
    """Return the names of the feature configurations."""
    names = []
    for feature in features:
        if not isinstance(feature, FeatureConfiguration):
            raise TypeError(f"features must hold FeatureConfiguration objects, got {feature!r}")
        names.append(feature.study_feature)
    return names


def _numerical_indices(features: Sequence[FeatureConfiguration]) -> list[int]:
    """Return the positions of the numerical (non-categorical) features."""
    return [
        index
        for index, feature in enumerate(features)
        if not isinstance(feature, CategoricalFeatureConfiguration)
    ]


def _frame(data: DataFrame | ndarray) -> DataFrame:
    """Return ``data`` as a DataFrame (an array gets the columns ``0, 1, ...``)."""
    if isinstance(data, DataFrame):
        return data
    array = np.asarray(data)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return DataFrame(array)


def _positive(name: str, value: object) -> float:
    """Return ``value`` as a positive finite float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {number}")
    return number


def _periods(
    periods: Mapping[str, float] | None, features: Sequence[FeatureConfiguration]
) -> dict[str, float]:
    """Return the validated period of each cyclic numerical feature."""
    if periods is None:
        return {}
    if not isinstance(periods, Mapping):
        raise TypeError("periods must map feature names to periods")
    numerical = {
        feature.study_feature
        for feature in features
        if not isinstance(feature, CategoricalFeatureConfiguration)
    }
    resolved: dict[str, float] = {}
    for name, period in periods.items():
        key = str(name)
        if key not in numerical:
            raise ValueError(f"periods names {key!r}, which is not a studied numerical feature")
        resolved[key] = _positive(f"periods[{key!r}]", period)
    return resolved


def _smoothing(
    smoothing: float | Mapping[str, float] | None, features: Sequence[FeatureConfiguration]
) -> dict[str, float]:
    """Return the validated smoothing ``lambda`` of each categorical feature."""
    categorical = {
        feature.study_feature: feature.n_categories
        for feature in features
        if isinstance(feature, CategoricalFeatureConfiguration)
    }
    if smoothing is None:
        values: dict[str, object] = dict.fromkeys(categorical, DEFAULT_SMOOTHING)
    elif isinstance(smoothing, Mapping):
        unknown = sorted(str(name) for name in smoothing if str(name) not in categorical)
        if unknown:
            raise ValueError(
                f"smoothing names {unknown}, which are not studied categorical features"
            )
        given = {str(name): value for name, value in smoothing.items()}
        values = {name: given.get(name, DEFAULT_SMOOTHING) for name in categorical}
    else:
        values = dict.fromkeys(categorical, smoothing)
    return {name: _lambda(name, value, categorical[name]) for name, value in values.items()}


def _lambda(name: str, value: object, gamma: int) -> float:
    """Return a smoothing ``lambda`` in ``[0, (gamma - 1) / gamma]``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"smoothing of {name!r} must be a real number, got {value!r}")
    number = float(value)
    upper = 1.0 if gamma < 2 else (gamma - 1) / gamma
    if not np.isfinite(number) or number < 0.0 or number > upper:
        raise ValueError(
            f"smoothing of {name!r} must be in [0, {upper}] for {gamma} categories, got {number}"
        )
    return number


def _categorical_factor(
    feature: CategoricalFeatureConfiguration, smoothing: Mapping[str, float]
) -> CategoricalKernel:
    """Return the one-dimensional Aitchison-Aitken factor of a categorical feature.

    A single category has no other category to smooth towards: it uses the
    indicator (same category 1, anything else 0).
    """
    gamma = feature.n_categories
    inner = NormalizedGaussianKernel(Bandwidth.from_value(_NEUTRAL_VARIANCE))
    smoothing_value = smoothing[feature.study_feature] if gamma >= 2 else 0.0
    return CategoricalKernel(inner, levels=[max(gamma, 2)], lambdas=[smoothing_value])


def _build_kernel(kernel: KernelFactory, bandwidth: Bandwidth, dimension: int) -> DegeneratedKernel:
    """Return ``kernel(bandwidth)`` after checking it is a kernel of ``dimension``."""
    built = kernel(bandwidth)
    if not isinstance(built, DegeneratedKernel):
        raise TypeError(f"kernel must build a DegeneratedKernel, got {type(built).__name__}")
    if built.dimension != dimension:
        raise ValueError(
            f"kernel built a {built.dimension}-dimensional kernel, expected {dimension}"
        )
    return built
