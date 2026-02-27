"""Kernel-based parametric distribution implementation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import integrate

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.kerneling.Kernel import Kernel
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class KernelDensityDistribution(Distribution):
    """Distribution induced by a kernel centered at a scalar location."""

    def __init__(self, kernel: Kernel, center: float = 0.0) -> None:
        if kernel.bandwidth() is None:
            raise ValueError("kernel must have a bandwidth configured")
        if kernel.dimension() != 1:
            raise ValueError("KernelDensityDistribution currently supports only univariate kernels")
        self._kernel = kernel
        self._center = float(center)

    def mean(self) -> float:
        """Return distribution mean."""
        return self._center

    def variance(self, ddof: int = 0) -> float:
        """Return distribution variance via numerical integration."""
        if ddof != 0:
            raise ValueError("ddof parameter is not applicable for analytical kernel variance.")

        def _integrand(x: float) -> float:
            return ((x - self._center) ** 2) * float(self.pdf(np.asarray([x], dtype=float))[0])

        low, high = self._integration_support()
        return float(integrate.quad(_integrand, low, high)[0])

    def moded(self) -> float:
        """Return distribution mode."""
        return self._center

    def median(self) -> float:
        """Return distribution median."""
        return self._center

    def pdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Evaluate the PDF."""
        x_arr = np.asarray(x, dtype=float)
        return np.asarray([self._kernel.apply(np.asarray([v]), np.asarray([self._center])) for v in x_arr], dtype=float)

    def maximum_pdf(self) -> float:
        """Return the PDF maximum value at kernel center."""
        return float(self.pdf(np.asarray([self._center], dtype=float))[0])

    def cdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Evaluate the CDF numerically."""
        x_arr = np.asarray(x, dtype=float)
        results = np.zeros_like(x_arr, dtype=float)
        low, _ = self._integration_support()
        for i, xi in enumerate(x_arr):
            if xi <= low:
                results[i] = 0.0
            else:
                results[i] = float(integrate.quad(lambda t: float(self.pdf(np.asarray([t]))[0]), low, xi)[0])
        return np.clip(results, 0.0, 1.0)

    def random_sample(self, n: int = 1, rng: RandomGenerator | None = None) -> NDArray[np.floating]:
        """Draw approximate samples via inverse-transform over a numeric grid."""
        if n < 1:
            raise ValueError("n must be >= 1")
        generator = rng or RandomGenerator()
        low, high = self._integration_support()
        grid = np.linspace(low, high, 1024)
        density = self.pdf(grid)
        density_sum = float(np.sum(density))
        if density_sum <= 0:
            raise ValueError("kernel produced a degenerate density")
        probs = density / density_sum
        sampled_idx = generator.from_pdf(probs.tolist(), n=n)
        return grid[np.asarray(sampled_idx, dtype=int)]

    def _integration_support(self) -> tuple[float, float]:
        """Return finite numerical support bounds based on bandwidth."""
        bw = self._kernel.bandwidth()
        assert bw is not None
        half_range = float(np.sqrt(bw.matrix()[0, 0]) * 8.0)
        if half_range <= 0:
            half_range = 1.0
        return self._center - half_range, self._center + half_range
