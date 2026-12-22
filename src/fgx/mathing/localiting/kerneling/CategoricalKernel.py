"""Categorical (Aitchison-Aitken) kernel locality wrapper."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_point, coerce_reference_matrix
from fgx.mathing.localiting.kerneling.Bandwidth import Bandwidth
from fgx.mathing.localiting.kerneling.DegeneratedKernel import DegeneratedKernel

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class CategoricalKernel(DegeneratedKernel):
    """Kernel locality where some dimensions are categorical.

    ``CategoricalKernel`` wraps another kernel and makes selected dimensions
    categorical. On a categorical dimension ``j`` with ``gamma_j`` categories
    and smoothing ``lambda_j`` it uses the Aitchison and Aitken (1976) discrete
    kernel of the paper's categorical l-PDP (paper Eq. (10))::

        K_j(x_j, y_j) = 1 - lambda_j               if x_j == y_j
                        lambda_j / (gamma_j - 1)   otherwise

    The locality is the wrapped kernel evaluated on the difference with every
    categorical component set to ``0``, times the product of every ``K_j``.

    ``lambda_j`` lies in ``[0, (gamma_j - 1) / gamma_j]``: ``0`` is the
    indicator kernel (same category only) and ``(gamma_j - 1) / gamma_j``
    weighs every category equally (no locality on that dimension).

    Note:
        Category equality is exact equality of the encoded values. Like the
        other degenerated kernels, the result is not an exact density; this is
        irrelevant for local-PDP weighting, where localities are normalized
        downstream.
    """

    def __init__(
        self,
        kernel: DegeneratedKernel,
        levels: Sequence[int | None],
        lambdas: Sequence[float | None],
    ) -> None:
        """Initialize the categorical kernel.

        Args:
            kernel: Kernel that computes the locality of the non-categorical
                dimensions. Its bandwidth becomes the default bandwidth.
            levels: One entry per dimension. An integer ``>= 2`` is the number
                of categories of that dimension; ``None`` keeps it continuous.
            lambdas: One entry per dimension. A real number in
                ``[0, (gamma - 1) / gamma]`` for each categorical dimension and
                ``None`` for each continuous one.

        Raises:
            TypeError: If ``kernel`` is not a :class:`DegeneratedKernel`, a
                level is neither ``None`` nor an integer, or a lambda is
                neither ``None`` nor a real number.
            ValueError: If ``levels`` or ``lambdas`` do not have one entry per
                kernel dimension, a level is lower than ``2``, a lambda is out
                of range, or the ``None`` entries of both sequences differ.
        """
        if not isinstance(kernel, DegeneratedKernel):
            raise TypeError("kernel must be a DegeneratedKernel instance")
        super().__init__(kernel.bandwidth)

        level_list = list(levels)
        lambda_list = list(lambdas)
        dimension = kernel.bandwidth.matrix.shape[0]
        if len(level_list) != dimension:
            raise ValueError("levels must have one entry per kernel dimension")
        if len(lambda_list) != dimension:
            raise ValueError("lambdas must have one entry per kernel dimension")

        same = np.ones(dimension, dtype=float)
        other = np.ones(dimension, dtype=float)
        for index, (level, smoothing) in enumerate(zip(level_list, lambda_list, strict=True)):
            if level is None and smoothing is None:
                continue
            if level is None or smoothing is None:
                raise ValueError("levels and lambdas must be None on the same dimensions")
            gamma = _validate_level(level)
            value = _validate_lambda(smoothing, gamma)
            same[index] = 1.0 - value
            other[index] = value / (gamma - 1)

        self._kernel = kernel
        self._levels: tuple[int | None, ...] = tuple(
            None if level is None else int(level) for level in level_list
        )
        self._lambdas: tuple[float | None, ...] = tuple(
            None if smoothing is None else float(smoothing) for smoothing in lambda_list
        )
        self._categorical_mask = np.asarray([level is not None for level in level_list], dtype=bool)
        self._same = same
        self._other = other

    @property
    def kernel(self) -> DegeneratedKernel:
        """Return the wrapped kernel."""
        return self._kernel

    @property
    def levels(self) -> tuple[int | None, ...]:
        """Return the number of categories of each dimension (``None`` if continuous)."""
        return self._levels

    @property
    def lambdas(self) -> tuple[float | None, ...]:
        """Return the smoothing of each dimension (``None`` if continuous)."""
        return self._lambdas

    def locality(
        self,
        point1: ndarray,
        point2: ndarray,
        bandwidth: Bandwidth | None = None,
    ) -> float:
        """Return the wrapped locality times the categorical factors.

        Args:
            point1: First point of dimension ``d``.
            point2: Second point of dimension ``d``.
            bandwidth: Optional bandwidth overriding the wrapped kernel's.

        Returns:
            The wrapped kernel on the continuous components times the
            Aitchison-Aitken factor of every categorical component.

        Raises:
            ValueError: If the points differ in shape or do not match the
                number of levels.
        """
        first = coerce_point(point1)
        second = coerce_point(point2)
        if first.shape != second.shape:
            raise ValueError("points must share the same shape")
        if first.size != self._categorical_mask.size:
            raise ValueError("point dimension must match the number of levels")

        difference = first - second
        factor = self._factors(difference.reshape(1, -1))[0]
        if not np.isfinite(factor):
            return self.min_locality()
        continuous = self._mask_categorical(difference)
        inner = self._kernel.locality(continuous, np.zeros_like(continuous), bandwidth)
        return float(inner * factor)

    def localities(
        self,
        point: ndarray,
        references: ndarray,
        bandwidth: Bandwidth | None = None,
    ) -> ndarray:
        """Return categorical localities of ``point`` against each reference row.

        Args:
            point: Point of dimension ``d``.
            references: ``(n, d)`` matrix of reference rows.
            bandwidth: Optional bandwidth overriding the wrapped kernel's.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``point`` does not match the number of levels or
                ``references`` cannot be read as rows of ``d`` values.
        """
        first = coerce_point(point)
        dimension = first.size
        if dimension != self._categorical_mask.size:
            raise ValueError("point dimension must match the number of levels")
        matrix = coerce_reference_matrix(references, dimension)

        differences = matrix - first
        factors = self._factors(differences)
        continuous = self._mask_categorical(differences)
        inner = self._kernel.localities(np.zeros(dimension), continuous, bandwidth)
        values = inner * np.where(np.isfinite(factors), factors, 0.0)
        return np.where(np.isfinite(factors), values, self.min_locality())

    def marginal(self, dimension: int) -> CategoricalKernel:
        """Return the one-dimensional categorical kernel of a single dimension.

        The wrapped kernel's marginal is wrapped again with that dimension's
        level and lambda, so a categorical dimension stays categorical.

        Args:
            dimension: Index of the dimension, in ``[0, d)``.

        Returns:
            The one-dimensional categorical kernel.
        """
        inner = self._kernel.marginal(dimension)
        index = int(dimension)
        return CategoricalKernel(
            inner, levels=[self._levels[index]], lambdas=[self._lambdas[index]]
        )

    def max_locality(self) -> float:
        """Return the wrapped maximum times the same-category factors.

        Returns:
            The locality of two identical points.
        """
        return float(self._kernel.max_locality() * np.prod(self._same))

    def min_locality(self) -> float:
        """Return the wrapped minimum times the other-category factors.

        Returns:
            The lowest locality the kernel can return.
        """
        return float(self._kernel.min_locality() * np.prod(self._other))

    def _apply(self, distance: float) -> float:
        """Delegate the kernel formula to the wrapped kernel."""
        return self._kernel._apply(distance)

    def _apply_array(self, distances: ndarray) -> ndarray:
        """Delegate the vectorized kernel formula to the wrapped kernel."""
        return self._kernel._apply_array(distances)

    def _max_locality(self) -> float:
        """Delegate the unscaled maximum to the wrapped kernel."""
        return self._kernel._max_locality()

    def _factors(self, differences: np.ndarray) -> np.ndarray:
        """Return the product of categorical factors for each difference row.

        A row with a non-finite categorical component returns ``nan``.
        """
        categorical = differences[:, self._categorical_mask]
        equal = categorical == 0.0
        per_dimension = np.where(
            equal, self._same[self._categorical_mask], self._other[self._categorical_mask]
        )
        factors = np.prod(per_dimension, axis=1)
        finite = np.all(np.isfinite(categorical), axis=1)
        return np.where(finite, factors, np.nan)

    def _mask_categorical(self, difference: np.ndarray) -> np.ndarray:
        """Return ``difference`` with every categorical component set to ``0``."""
        masked = np.array(difference, dtype=float, copy=True)
        masked[..., self._categorical_mask] = 0.0
        return masked


def _validate_level(level: object) -> int:
    """Return ``level`` as an integer number of categories ``>= 2``."""
    if isinstance(level, bool) or not isinstance(level, Integral):
        raise TypeError("each level must be None or an integer")
    if int(level) < 2:
        raise ValueError("each level must be at least 2")
    return int(level)


def _validate_lambda(smoothing: object, gamma: int) -> float:
    """Return ``smoothing`` when it lies in ``[0, (gamma - 1) / gamma]``."""
    if isinstance(smoothing, bool) or not isinstance(smoothing, Real):
        raise TypeError("each lambda must be None or a real number")
    value = float(smoothing)
    upper = (gamma - 1) / gamma
    if not np.isfinite(value) or value < 0.0 or value > upper:
        raise ValueError(f"lambda must be in [0, {upper}] for {gamma} categories")
    return value
