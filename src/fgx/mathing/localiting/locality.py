"""Locality functions used to compare two points."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from fgx.mathing.kerneling.Kernel import Kernel
from fgx.mathing.localiting.MarginalDivision import MarginalDivision


class Locality(ABC):
    """Abstract locality metric for two points."""

    @abstractmethod
    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        """Evaluate locality between ``x`` and ``y``."""

    def dimension_supported(self) -> int:
        """Return supported dimensionality, ``-1`` means any."""
        return -1

    def max(self) -> float:
        """Return theoretical maximum locality score."""
        return 1.0

    def reckon(self, x: np.ndarray, y: np.ndarray) -> float:
        """Alias to call style."""
        return self(x, y)


class UniformLocality(Locality):
    """Locality where every pair is fully local."""

    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        return 1.0


class NonLocality(Locality):
    """Locality where every pair is non-local."""

    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        return 0.0


class KernelLocality(Locality):
    """Locality induced by a kernel value."""

    def __init__(self, kernel: Kernel) -> None:
        self.kernel = kernel

    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(self.kernel(x, y))

    def max(self) -> float:
        if self.kernel.dimension() is None:
            return 1.0
        return float(self.kernel.maximum())


class MarginalLocality(Locality):
    """Locality based on whether points share the same marginal bin."""

    def __init__(self, marginal_division: MarginalDivision) -> None:
        self.marginal_division = marginal_division

    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        x_value = float(np.asarray(x).reshape(-1)[0])
        y_value = float(np.asarray(y).reshape(-1)[0])
        return 1.0 if self.marginal_division(x_value, y_value) else 0.0


class DeltaLocality(Locality):
    """Locality equal to 1 only for near-identical points."""

    def __init__(self, threshold: float = 1e-5) -> None:
        self.threshold = threshold

    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        return 1.0 if np.linalg.norm(np.asarray(x) - np.asarray(y)) < self.threshold else 0.0


class CategoricalLocality(Locality):
    """Locality for categorical values with fallback weight ``w``."""

    def __init__(self, w: float) -> None:
        self.w = float(w)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        return 1.0 if np.array_equal(x, y) else self.w


class MultidimensionalLocality(Locality):
    """Locality as the product of independent per-dimension localities."""

    def __init__(self, localities: list[Locality]) -> None:
        self.localities = localities

    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        x_arr = np.asarray(x)
        y_arr = np.asarray(y)
        values = [locality(x_arr[i], y_arr[i]) for i, locality in enumerate(self.localities)]
        return float(np.prod(values))

    def dimension_supported(self) -> int:
        return len(self.localities)
