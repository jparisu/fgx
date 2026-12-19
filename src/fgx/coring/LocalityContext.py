"""Locality context for named locality registration and grid weighting."""

from __future__ import annotations

from math import pi

import numpy as np
from numpy import ndarray

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring._shared import column_label
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    FeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.mathing.dataholding import Grid, HyperPlane
from fgx.mathing.localiting import DeltaLocality, Locality, UniformLocality
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CategoricalKernel,
    CyclicKernel,
    DegeneratedKernel,
    EpanechnikovKernel,
    NormalizedGaussianKernel,
    TriangularKernel,
    UniformKernel,
)
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality
from fgx.utilizing.structuring import GenericRegistry

# Variance of a categorical dimension inside the built-in product kernel. The
# categorical components of the difference are always 0, so this dimension
# contributes (2 pi)^(-1/2) * (1 / (2 pi))^(-1/2) = 1 to the normalized
# Gaussian: the kernel is exactly the paper's Gaussian over the numerical
# features times the Aitchison-Aitken factors (paper units).
_NEUTRAL_VARIANCE = 1.0 / (2.0 * pi)

# The other base kernels have no per-dimension constant, only the |H|^(-1/2)
# factor, so a unit variance leaves the numerical kernel unchanged.
_UNIT_VARIANCE = 1.0

# Base kernel classes of the built-in "kernel" locality, by the names of
# NumericalFeatureConfiguration.KERNELS, with the variance that makes a
# categorical dimension neutral.
_BASE_KERNELS: dict[str, tuple[type[DegeneratedKernel], float]] = {
    "gaussian": (NormalizedGaussianKernel, _NEUTRAL_VARIANCE),
    "epanechnikov": (EpanechnikovKernel, _UNIT_VARIANCE),
    "triangular": (TriangularKernel, _UNIT_VARIANCE),
    "uniform": (UniformKernel, _UNIT_VARIANCE),
}

# Localities whose value does not depend on the argument order, so the
# diagonal weights may loop over whichever side (grid points or instances) is
# shorter.
_SYMMETRIC_LOCALITIES = (DegeneratedKernel, MarginalLocality, UniformLocality, DeltaLocality)


class LocalityContext:
    """Store named locality implementations and derive grid-aligned weights.

    Localities are evaluated on the **studied features only**: the weight of
    grid point ``g`` for instance ``i`` is ``L(x_S^(i), x_S^g)``, the paper's
    ``K_HS(x_S, x_S^(i))``, where ``L`` is a locality over the ``|S|``
    studied dimensions. The complement features ``x_C`` never enter the
    locality (in the virtual grid they always equal the instance's own values),
    so they may be of any dtype, strings included. The coordinates of the
    studied features are :meth:`reference_points` (the instances) and
    :meth:`grid_points` (the grid): numerical features keep their values and
    categorical features use their category codes (see
    :meth:`CategoricalFeatureConfiguration.encode`).

    Built-in entries are registered on construction:

    - ``"kernel"``: the l-PDP kernel over ``S`` (paper Eq. (7)).
      Numerical features use a
      :class:`~fgx.mathing.localiting.kerneling.NormalizedGaussianKernel` with
      the paper's Silverman diagonal bandwidth
      ``h_j = (4 / ((d + 2) N))^(1 / (d + 4)) sigma_j`` computed on the
      reference data, where ``d`` is the number of numerical studied features
      (``|S|`` when all are numerical); a constant feature gets ``h_j = 1``.
      Each width is multiplied by the feature's ``bandwidth_factor``
      (``1`` by default), and the numerical features' ``kernel`` selects
      another base kernel (``"epanechnikov"``, ``"triangular"`` or
      ``"uniform"``) over the same scaled distance; with the defaults the
      kernel is the paper's.
      Features with a ``period`` are wrapped in a
      :class:`~fgx.mathing.localiting.kerneling.CyclicKernel`. Categorical
      features multiply the Aitchison-Aitken factor of paper Eq. (10)
      (:class:`~fgx.mathing.localiting.kerneling.CategoricalKernel`, with the
      configuration's ``smoothing``). The sum of its weights is the paper's
      normalization factor ``K_{x_S}``. With the Gaussian it is a product of
      per-feature kernels and ``K_{x_S} ~= N p(x_S)``; with several studied
      features the bounded kernels use the joint scaled distance (a radial
      kernel), so their ``K_{x_S}`` is only proportional to the density.
    - ``"marginal"``: the m-PDP bin indicator over ``S``
      (:class:`~fgx.mathing.localiting.marginalizing.MarginalLocality`, product
      of dimensions): numerical features use the univariate Silverman bins of
      :meth:`BinLimits.from_silverman_bins`, categorical features one bin per
      category.
    - ``"uniform"``: :class:`~fgx.mathing.localiting.UniformLocality` with
      constant value ``1.0`` (the PDP, paper Eq. (2)).

    With no studied feature the built-in ``"kernel"`` and ``"marginal"`` are
    uniform localities: every instance is only compared with itself.
    """

    def __init__(self, configuration_context: ConfigurationContext) -> None:
        """Initialize the locality context.

        Args:
            configuration_context: Configuration context whose virtual dataset
                will be weighted by registered locality functions.

        Raises:
            ValueError: If a studied numerical feature of the reference
                dataset contains missing or infinite values, a studied
                categorical feature contains missing values, or the studied
                numerical features name different base kernels.
        """
        self.configuration_context = configuration_context
        self.registry = GenericRegistry(Locality)  # type: ignore[type-abstract]
        self._weights_cache: dict[tuple[str, tuple[object, ...]], tuple[Locality, HyperPlane]] = {}
        self._virtual_points: ndarray | None = None
        self._reference_points = _reference_points(configuration_context)
        self._grid_points = _grid_points(configuration_context)
        self._register_builtins()

    def register(self, name: str, locality: Locality) -> None:
        """Register a locality implementation under a name.

        A locality used by :meth:`diagonal_weights` must be defined over the
        ``|S|`` studied features (see :meth:`reference_points`).

        Args:
            name: Name under which the locality is registered.
            locality: Locality implementation.

        Raises:
            TypeError: If ``locality`` is not a :class:`Locality`.
            KeyError: If ``name`` is already registered.
        """
        self.registry.register(name, locality)

    def reference_points(self) -> ndarray:
        """Return the studied-feature coordinates of every reference instance.

        Row ``i`` is ``x_S^(i)``: one column per studied feature, in the
        configured order. Numerical features keep their values; categorical
        features use their category codes (``-1`` for a value that is not one
        of the configured categories).

        Returns:
            Read-only float array of shape ``(N, |S|)``.
        """
        return self._reference_points

    def grid_points(self) -> ndarray:
        """Return the studied-feature coordinates of every grid point.

        Entry ``[j_1, ..., j_k]`` is the point ``x_S`` made of the ``j``-th
        candidate value of each studied feature, encoded like
        :meth:`reference_points`.

        Returns:
            Read-only float array of shape ``(len(values_1), ..., len(values_k), |S|)``.
        """
        return self._grid_points

    def weights(self, name: str, point: ndarray) -> HyperPlane:
        """Return locality weights of a full point against every virtual row.

        Unlike :meth:`diagonal_weights`, this compares ``point`` with whole
        virtual rows, every dataset column included, as in
        ``locality(point, virtual_row)``. Both ``point`` and the registered
        locality must therefore span every dataset column, and the dataset
        must be numeric. Results are cached per ``(name, point)``.

        Args:
            name: Registered locality name.
            point: Point with one value per dataset column.

        Returns:
            Weights over the grid of the configuration context.

        Raises:
            KeyError: If ``name`` is not registered.
            ValueError: If the virtual dataset is not numeric or ``point`` does
                not match the locality dimension.
        """
        point_array = np.asarray(point, dtype=float).reshape(-1)
        cache_key = (name, tuple(point_array.tolist()))
        locality = self.registry.get(name)
        cached = self._weights_cache.get(cache_key)
        if cached is not None and cached[0] is locality:
            return cached[1]

        grid = self.configuration_context.get_grid()
        values = np.asarray(
            locality.localities(point_array, self._virtual_matrix()), dtype=float
        ).reshape(grid.shape())
        weights = HyperPlane(grid, values)
        self._weights_cache[cache_key] = (locality, weights)
        return weights

    def diagonal_weights(self, name: str, grid: Grid | None = None) -> HyperPlane:
        """Return the locality weight of every grid point for every instance.

        For grid point ``g`` and reference instance ``i`` the weight is
        ``locality(x_S^(i), x_S^g)`` on the studied features, the kernel
        ``K_HS(x_S, x_S^(i))`` of the l-PDP estimator (paper Eq. (7)) or the
        bin indicator of the m-PDP. This is the weight
        :meth:`ExplanationContext.generate` pairs with each ICE prediction.
        The locality is evaluated with its vectorized
        :meth:`Locality.localities`, one call per grid point or per instance
        (whichever is fewer, for the built-in symmetric localities).

        Args:
            name: Registered locality name.
            grid: Grid the returned hyperplane must be bound to. Defaults to
                the configuration context grid; callers that need the result
                to share a grid instance with the predictions (see
                :class:`~fgx.coring.FGXplanation.FGXplanation`) should pass that
                grid explicitly.

        Returns:
            Weights of shape ``grid.shape()``.

        Raises:
            KeyError: If ``name`` is not registered.
            ValueError: If ``grid`` does not have the configuration context
                grid shape, or the locality is not defined over the ``|S|``
                studied features.
        """
        locality = self.registry.get(name)
        if grid is None:
            grid = self.configuration_context.get_grid()
        expected_shape = self._grid_points.shape[:-1] + (self._reference_points.shape[0],)
        grid_shape = grid.shape()
        if grid_shape != expected_shape:
            raise ValueError(
                f"grid shape {grid_shape} does not match the configuration grid {expected_shape}"
            )

        dimension = self._reference_points.shape[1]
        if dimension == 0:
            return HyperPlane(grid, np.ones(grid_shape, dtype=float))

        self._validate_dimension(name, locality, dimension)
        points = self._grid_points.reshape(-1, dimension)
        values = _pairwise_localities(locality, points, self._reference_points)
        return HyperPlane(grid, values.reshape(grid_shape))

    def _validate_dimension(self, name: str, locality: Locality, dimension: int) -> None:
        """Raise when a locality of known dimension does not match ``|S|``."""
        locality_dimension = _locality_dimension(locality)
        if locality_dimension is not None and locality_dimension != dimension:
            features = self.configuration_context.features_to_study()
            raise ValueError(
                f"Locality '{name}' is defined over {locality_dimension} dimension(s), but "
                f"localities are evaluated on the {dimension} studied feature(s) {features}; "
                "register a locality over the studied features only"
            )

    def _virtual_matrix(self) -> ndarray:
        """Return the cached float matrix of the full virtual dataset."""
        if self._virtual_points is None:
            frame = self.configuration_context.virtual_dataframe()
            try:
                self._virtual_points = np.asarray(frame.to_numpy(dtype=float), dtype=float)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "weights() compares full virtual rows and needs an all-numeric dataset; "
                    "use diagonal_weights() for datasets with non-numeric columns"
                ) from error
        return self._virtual_points

    def _register_builtins(self) -> None:
        """Register the default built-in locality implementations."""
        configurations = self.configuration_context.feature_configurations
        if len(configurations) == 0:
            self.registry.register("marginal", UniformLocality())
            self.registry.register("kernel", UniformLocality())
        else:
            self.registry.register(
                "marginal", _default_marginal_locality(configurations, self._reference_points)
            )
            self.registry.register(
                "kernel", _default_kernel_locality(configurations, self._reference_points)
            )
        self.registry.register("uniform", UniformLocality())


def _reference_points(configuration_context: ConfigurationContext) -> ndarray:
    """Return the read-only ``(N, |S|)`` studied-feature coordinates of the instances."""
    reference = configuration_context.reference_dataframe()
    columns: list[ndarray] = []
    for configuration in configuration_context.feature_configurations:
        column = reference[column_label(reference, configuration.study_feature)]
        if isinstance(configuration, CategoricalFeatureConfiguration):
            if bool(column.isna().any()):
                raise ValueError(
                    f"Studied feature '{configuration.study_feature}' contains missing values"
                )
            columns.append(configuration.encode(column))
            continue
        coordinates = configuration.encode(column)
        if not np.all(np.isfinite(coordinates)):
            raise ValueError(
                f"Studied feature '{configuration.study_feature}' contains missing or "
                "infinite values; impute or drop them before explaining"
            )
        columns.append(coordinates)

    if columns:
        points = np.column_stack(columns).astype(float)
    else:
        points = np.empty((len(reference), 0), dtype=float)
    points.setflags(write=False)
    return points


def _grid_points(configuration_context: ConfigurationContext) -> ndarray:
    """Return the read-only studied-feature coordinates of every grid point."""
    configurations = configuration_context.feature_configurations
    axes = [configuration.encode(configuration.feature_values) for configuration in configurations]
    if axes:
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).astype(float)
    else:
        points = np.empty((0,), dtype=float)
    points.setflags(write=False)
    return points


def _default_kernel_locality(
    configurations: list[FeatureConfiguration], reference: ndarray
) -> DegeneratedKernel:
    """Return the built-in l-PDP product kernel over the studied features."""
    categorical = [
        isinstance(configuration, CategoricalFeatureConfiguration)
        for configuration in configurations
    ]
    numerical = [index for index, is_categorical in enumerate(categorical) if not is_categorical]
    kernel_type, neutral_variance = _BASE_KERNELS[_base_kernel_name(configurations)]

    variances = np.full(len(configurations), neutral_variance, dtype=float)
    if numerical:
        data = reference[:, numerical]
        if data.shape[0] >= 2:
            widths = Bandwidth.from_silverman(data, dimensions=len(numerical)).widths
        else:
            widths = np.ones(len(numerical), dtype=float)
        factors = np.array(
            [_bandwidth_factor(configurations[index]) for index in numerical], dtype=float
        )
        variances[numerical] = (widths * factors) ** 2
    kernel: DegeneratedKernel = kernel_type(Bandwidth.from_diagonal(variances))

    periods = [
        configuration.period if isinstance(configuration, NumericalFeatureConfiguration) else None
        for configuration in configurations
    ]
    if any(period is not None for period in periods):
        kernel = CyclicKernel(kernel, periods=periods)

    if any(categorical):
        levels: list[int | None] = []
        lambdas: list[float | None] = []
        for configuration in configurations:
            if isinstance(configuration, CategoricalFeatureConfiguration):
                gamma = configuration.n_categories
                # A single category has no other category to smooth towards:
                # use the indicator (same category 1, anything else 0).
                levels.append(max(gamma, 2))
                lambdas.append(configuration.smoothing if gamma >= 2 else 0.0)
            else:
                levels.append(None)
                lambdas.append(None)
        kernel = CategoricalKernel(kernel, levels=levels, lambdas=lambdas)
    return kernel


def _base_kernel_name(configurations: list[FeatureConfiguration]) -> str:
    """Return the base kernel shared by the studied numerical features.

    Without numerical features the base kernel is the Gaussian: only the
    Aitchison-Aitken factors of the categorical features then vary.

    Raises:
        ValueError: If the numerical features name different base kernels.
    """
    names = {
        configuration.kernel
        for configuration in configurations
        if isinstance(configuration, NumericalFeatureConfiguration)
    }
    if len(names) > 1:
        raise ValueError(
            "studied numerical features must share one base kernel for the built-in "
            f"'kernel' locality, got {sorted(names)}"
        )
    return names.pop() if names else "gaussian"


def _bandwidth_factor(configuration: FeatureConfiguration) -> float:
    """Return the Silverman-width factor of a numerical feature (``1`` otherwise)."""
    if isinstance(configuration, NumericalFeatureConfiguration):
        return configuration.bandwidth_factor
    return 1.0


def _default_marginal_locality(
    configurations: list[FeatureConfiguration], reference: ndarray
) -> MarginalLocality:
    """Return the built-in m-PDP bin locality over the studied features.

    Dimensions are combined by product, so the weight is ``1`` when the
    instance shares the bin ``R(x_S)`` of the grid point in every studied
    dimension and ``0`` otherwise (paper m-PDP).
    """
    numerical = [
        index
        for index, configuration in enumerate(configurations)
        if not isinstance(configuration, CategoricalFeatureConfiguration)
    ]
    numerical_limits: dict[int, ndarray] = {}
    if numerical:
        data = reference[:, numerical]
        if data.shape[0] >= 2:
            limits = BinLimits.from_silverman_bins(data).limits
        else:
            limits = [np.array([value - 0.5, value + 0.5]) for value in data[0]]
        numerical_limits = dict(zip(numerical, limits, strict=True))

    bin_limits: list[ndarray] = []
    for index, configuration in enumerate(configurations):
        if isinstance(configuration, CategoricalFeatureConfiguration):
            bin_limits.append(np.arange(configuration.n_categories + 1, dtype=float) - 0.5)
        else:
            bin_limits.append(numerical_limits[index])
    return MarginalLocality(bin_limits, dimension_independence="multiplication")


def _locality_dimension(locality: Locality) -> int | None:
    """Return the point dimension a locality is defined over, when it is known."""
    if isinstance(locality, DegeneratedKernel):
        return int(locality.bandwidth.matrix.shape[0])
    if isinstance(locality, MarginalLocality):
        return len(locality.bin_limits)
    return None


def _pairwise_localities(locality: Locality, points: ndarray, references: ndarray) -> ndarray:
    """Return the ``(G, N)`` matrix ``locality(references[n], points[g])``.

    Symmetric built-in localities loop over the shorter side; any other
    locality keeps the ``(instance, grid point)`` argument order.
    """
    n_points = points.shape[0]
    n_references = references.shape[0]
    if n_points == 0 or n_references == 0:
        return np.empty((n_points, n_references), dtype=float)
    if isinstance(locality, _SYMMETRIC_LOCALITIES) and n_points <= n_references:
        return np.stack(
            [np.asarray(locality.localities(point, references), dtype=float) for point in points]
        )
    columns = [np.asarray(locality.localities(row, points), dtype=float) for row in references]
    return np.stack(columns, axis=1)
