from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod

import numpy as np

from fgx.mathing.kerneling.Bandwidth import Bandwidth

logger = logging.getLogger(__name__)


class Kernel(ABC):
    """
    Abstract base class for kernel functions.

    A kernel function is a mathematical function with the following properties:
    1. It is non-negative: K(x) >= 0 for all x.
    2. It integrates to one over the entire real line.
    3. It is symmetric: K(x) = K(-x) for all x.

    The kernels implemented here are multi variants with size N.
    The arguments are 2 vectors of size N, and the bandwidth is a matrix of size NxN.

    Mathematical note:
        These kernels are all stationary, meaning they depend only on the distance between points,
        not on their absolute positions.
        This is a requirement for KDE.

    Implementation note:
        These kernels uses Bandwidth class for efficient matrix computation.
    """

    def __init__(self, bandwidth: Bandwidth | None = None):
        """
        Initialize a kernel with the given bandwidth.

        Args:
            bandwidth (Bandwidth | None): The bandwidth matrix of the kernel.
                If None, it must be provided when applying the kernel.

        Returns:
            None
        """
        self._bandwidth: Bandwidth | None = bandwidth

    def set_bandwidth(self, bandwidth: Bandwidth) -> None:
        """
        Set the bandwidth of the kernel.

        Args:
            bandwidth (Bandwidth): The bandwidth matrix of the kernel.

        Returns:
            None
        """
        self._bandwidth = bandwidth

    def bandwidth(self) -> Bandwidth | None:
        """
        Get the bandwidth of the kernel.

        Returns:
            Bandwidth | None: The bandwidth matrix of the kernel.
        """
        return self._bandwidth

    def dimension(self) -> int | None:
        """
        Get the dimension of the kernel based on its bandwidth.

        Returns:
            int | None: The dimension of the kernel, or None if bandwidth is not set.
        """
        if self._bandwidth is None:
            return None
        return self._bandwidth.dimension()

    @abstractmethod
    def _apply(self, x: float) -> float:
        """
        Apply the kernel function to the given distance.

        This is a bandwidth-agnostic function to simplify the implementation
        of stationary kernels.

        Args:
            x (float): Distance-like scalar transformed by bandwidth logic.

        Returns:
            float: The kernel value at the given distance.

        Raises:
            NotImplementedError: This method must be implemented by subclasses.
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement _apply method.")

    def apply(self, a: np.ndarray, b: np.ndarray, bandwidth: Bandwidth | None = None) -> float:
        """
        Apply the kernel function to the given points with the specified bandwidth.

        Args:
            a (np.ndarray): First point as a numpy array.
            b (np.ndarray): Second point as a numpy array.
            bandwidth (Bandwidth | None): The bandwidth matrix of the kernel.
                If None, the kernel's internal bandwidth is used.

        Returns:
            float: The kernel value between the two points. A non-negative real number.
        """
        if bandwidth is None:
            bandwidth = self._bandwidth
        if bandwidth is None:
            raise ValueError("Bandwidth must be provided either in the kernel or as an argument.")

        # Calculate distance to apply kernel
        d = a - b

        # If a and b are unidimensiona, convert to array
        if d.ndim == 0:
            d = np.array([d])

        x = d.T @ bandwidth.inverse() @ d

        # Apply specific kernel
        k = self._apply(x)

        # Normalize by bandwidth determinant
        result = k / math.sqrt(bandwidth.determinant())

        return result

    def __call__(self, a: np.ndarray, b: np.ndarray, bandwidth: Bandwidth | None = None) -> float:
        """
        Alias for apply method to allow the kernel to be used as a callable.

        Args:
            a (np.ndarray): First point as a numpy array.
            b (np.ndarray): Second point as a numpy array.
            bandwidth (Bandwidth | None): Optional bandwidth override.

        Returns:
            float: Kernel value between points.
        """
        return self.apply(a, b, bandwidth=bandwidth)

    def __str__(self) -> str:
        """
        Return a string representation of the kernel.

        Returns:
            str: A string representation including the kernel class name and bandwidth.
        """
        return f"{self.__class__.__name__}_{self._bandwidth}"

    def maximum(self, bandwidth: Bandwidth | None = None) -> float:
        """
        Calculate the maximum value of the kernel function.

        The maximum occurs at zero distance (when a == b).

        Args:
            bandwidth (Bandwidth | None): The bandwidth matrix to use for calculation.
                If None, the kernel's internal bandwidth is used.

        Returns:
            float: The maximum kernel value.
        """
        dim = self.dimension()
        if dim is None:
            raise ValueError("Kernel bandwidth is not set.")
        zeros = np.zeros(dim)
        return self.apply(zeros, zeros, bandwidth=bandwidth)
