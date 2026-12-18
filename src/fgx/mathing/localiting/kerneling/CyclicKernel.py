"""Cyclic (modulo) kernel locality wrapper."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_point, coerce_reference_matrix
from fgx.mathing.localiting.kerneling.Bandwidth import Bandwidth
from fgx.mathing.localiting.kerneling.DegeneratedKernel import DegeneratedKernel

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class CyclicKernel(DegeneratedKernel):
    """Kernel locality where some dimensions wrap around a period.

    ``CyclicKernel`` wraps another kernel and makes selected dimensions
    cyclic. Before the wrapped kernel sees the difference ``p1 - p2``, each
    cyclic component ``d`` with period ``P`` is replaced by the shortest
    signed distance around the cycle::

        d_wrapped = d - P * round(d / P)      # |d_wrapped| <= P / 2

    For a month feature encoded ``1..12`` with ``P = 12``, January and
    December are therefore at distance ``1`` instead of ``11``. Dimensions
    whose period is ``None`` keep the usual linear difference.

    This is the paper's cyclic kernel ``K(x_S, x_S^(i)) =
    K~(min((x_S - x_S^(i)) mod P, (x_S^(i) - x_S) mod P))``, the inner kernel
    ``K~`` evaluated on the shortest distance modulo the period ``P`` (paper,
    bike-sharing month feature).

    Because every kernel depends only on the difference between both points,
    the wrapped kernel is evaluated on the wrapped difference against the
    origin, so its formula, bandwidth scaling and (for normalized
    :class:`~fgx.mathing.localiting.kerneling.Kernel.Kernel` subclasses)
    density normalization are reused unchanged.

    Note:
        On a cycle the kernel is no longer an exact density (the tails beyond
        ``P / 2`` are folded away). This is irrelevant for local-PDP
        weighting, where localities are normalized downstream.
    """

    def __init__(self, kernel: DegeneratedKernel, periods: Sequence[float | None]) -> None:
        """Initialize the cyclic kernel.

        Args:
            kernel: Kernel that computes the locality from the wrapped
                difference. Its bandwidth becomes the default bandwidth.
            periods: One entry per dimension. A positive finite number makes
                that dimension cyclic with that period; ``None`` keeps it
                linear.

        Raises:
            TypeError: If ``kernel`` is not a :class:`DegeneratedKernel` or a
                period is neither ``None`` nor a real number.
            ValueError: If the number of periods does not match the kernel
                bandwidth dimension, or a period is not positive and finite.
        """
        if not isinstance(kernel, DegeneratedKernel):
            raise TypeError("kernel must be a DegeneratedKernel instance")
        super().__init__(kernel.bandwidth)

        period_list = list(periods)
        dimension = kernel.bandwidth.matrix.shape[0]
        if len(period_list) != dimension:
            raise ValueError("periods must have one entry per kernel dimension")

        values = np.zeros(dimension, dtype=float)
        for index, period in enumerate(period_list):
            if period is None:
                continue
            if isinstance(period, bool) or not isinstance(period, Real):
                raise TypeError("each period must be None or a real number")
            if not np.isfinite(float(period)) or float(period) <= 0.0:
                raise ValueError("each period must be positive and finite")
            values[index] = float(period)

        self._kernel = kernel
        self._periods: tuple[float | None, ...] = tuple(
            None if period is None else float(period) for period in period_list
        )
        self._period_values = values
        self._cyclic_mask = values > 0.0

    @property
    def kernel(self) -> DegeneratedKernel:
        """Return the wrapped kernel."""
        return self._kernel

    @property
    def periods(self) -> tuple[float | None, ...]:
        """Return the period of each dimension (``None`` for linear ones)."""
        return self._periods

    def locality(
        self,
        point1: ndarray,
        point2: ndarray,
        bandwidth: Bandwidth | None = None,
    ) -> float:
        """Return the wrapped kernel locality on the cyclic difference.

        Args:
            point1: First point of dimension ``d``.
            point2: Second point of dimension ``d``.
            bandwidth: Optional bandwidth overriding the wrapped kernel's.

        Returns:
            The wrapped kernel evaluated on the wrapped difference.

        Raises:
            ValueError: If the points differ in shape or do not match the
                number of periods.
        """
        first = coerce_point(point1)
        second = coerce_point(point2)
        if first.shape != second.shape:
            raise ValueError("points must share the same shape")
        if first.size != self._period_values.size:
            raise ValueError("point dimension must match the number of periods")

        difference = self._wrap(first - second)
        return self._kernel.locality(difference, np.zeros_like(difference), bandwidth)

    def localities(
        self,
        point: ndarray,
        references: ndarray,
        bandwidth: Bandwidth | None = None,
    ) -> ndarray:
        """Return wrapped kernel localities of ``point`` against each row.

        Args:
            point: Point of dimension ``d``.
            references: ``(n, d)`` matrix of reference rows.
            bandwidth: Optional bandwidth overriding the wrapped kernel's.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``point`` does not match the number of periods or
                ``references`` cannot be read as rows of ``d`` values.
        """
        first = coerce_point(point)
        dimension = first.size
        if dimension != self._period_values.size:
            raise ValueError("point dimension must match the number of periods")
        matrix = coerce_reference_matrix(references, dimension)

        differences = self._wrap(matrix - first)
        return self._kernel.localities(np.zeros(dimension), differences, bandwidth)

    def marginal(self, dimension: int) -> CyclicKernel:
        """Return the one-dimensional cyclic kernel of a single dimension.

        The wrapped kernel's marginal is wrapped again with that dimension's
        period, so a cyclic dimension stays cyclic (``None`` stays linear).

        Args:
            dimension: Index of the dimension, in ``[0, d)``.

        Returns:
            The one-dimensional cyclic kernel.
        """
        inner = self._kernel.marginal(dimension)
        return CyclicKernel(inner, periods=[self._periods[int(dimension)]])

    def max_locality(self) -> float:
        """Return the wrapped kernel maximum locality.

        Returns:
            The wrapped kernel's :meth:`max_locality`.
        """
        return self._kernel.max_locality()

    def min_locality(self) -> float:
        """Return the wrapped kernel minimum locality.

        Returns:
            The wrapped kernel's :meth:`min_locality`.
        """
        return self._kernel.min_locality()

    def _apply(self, distance: float) -> float:
        """Delegate the kernel formula to the wrapped kernel."""
        return self._kernel._apply(distance)

    def _apply_array(self, distances: ndarray) -> ndarray:
        """Delegate the vectorized kernel formula to the wrapped kernel."""
        return self._kernel._apply_array(distances)

    def _max_locality(self) -> float:
        """Delegate the unscaled maximum to the wrapped kernel."""
        return self._kernel._max_locality()

    def _wrap(self, difference: np.ndarray) -> np.ndarray:
        """Return ``difference`` with cyclic components mapped to ``[-P/2, P/2]``.

        Works on a single difference vector or on an ``(n, d)`` matrix of
        differences. Non-finite components become ``nan`` so the wrapped
        kernel falls back to its minimum locality.
        """
        if not np.any(self._cyclic_mask):
            return difference
        wrapped = np.array(difference, dtype=float, copy=True)
        periods = self._period_values[self._cyclic_mask]
        cyclic = wrapped[..., self._cyclic_mask]
        with np.errstate(invalid="ignore"):
            wrapped[..., self._cyclic_mask] = cyclic - periods * np.round(cyclic / periods)
        return wrapped
