from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.Kernel import Kernel

logger = logging.getLogger(__name__)


class UnivariateKernel(Kernel):
    """
    1D kernel for univariate data.

    This is a specialization of the Kernel class for one-dimensional data.
    It wraps the functions to handle single float inputs instead of arrays.
    """

    def __init__(self, bandwidth: Bandwidth | float | None = None):
        """
        Initialize a univariate kernel with the given bandwidth.

        Args:
            bandwidth (Bandwidth | float | None): The bandwidth of the kernel.
                Can be a Bandwidth object, a float value, or None.
                If a float is provided, it will be converted to a Bandwidth object.
                If None, it must be provided when applying the kernel.
        """
        # If bandwidth is a float, convert it to UnivariateBandwidth
        if isinstance(bandwidth, float):
            bandwidth = Bandwidth.build_univariate(bandwidth)

        # Convert bandwidth to numpy matrix 1x1
        super().__init__(bandwidth=bandwidth)

    def univariate_apply(self, a: float, b: float, bandwidth: Bandwidth | float | None = None) -> float:
        """
        Apply the kernel function to the given scalar points with the specified bandwidth.

        Args:
            a (float): First point as a scalar value.
            b (float): Second point as a scalar value.
            bandwidth (Bandwidth | float | None): The bandwidth of the kernel.
                Can be a Bandwidth object, a float value, or None.
                If None, the kernel's internal bandwidth is used.

        Returns:
            float: The kernel value between the two points. A non-negative real number.
        """
        # Convert inputs to numpy arrays
        a_array = np.array([a])
        b_array = np.array([b])

        # If bandwidth is a float, convert it to UnivariateBandwidth
        if isinstance(bandwidth, float):
            bandwidth = Bandwidth.build_univariate(bandwidth)

        return super().apply(a_array, b_array, bandwidth=bandwidth)


class UniformKernel(Kernel):
    """
    Uniform kernel function.

    The uniform kernel is defined as 0.5 if |x| <= 1, and 0 otherwise.
    """

    def _apply(self, x: float) -> float:
        """
        Apply the uniform kernel function.

        Args:
            x (float): The Mahalanobis distance between two points.

        Returns:
            float: 0.5 if the distance is less than or equal to 1, otherwise 0.
        """
        return 0.5 if abs(x) <= 1 else 0


class TriangularKernel(Kernel):
    """
    Triangular kernel function.

    The triangular kernel decreases linearly from 1 at the center to 0 at the edges.
    """

    def _apply(self, x: float) -> float:
        """
        Apply the triangular kernel function.

        Args:
            x (float): The Mahalanobis distance between two points.

        Returns:
            float: The kernel value, decreasing linearly from 1 to 0 as distance increases.
        """
        return max(0, 1 - abs(x))


class EpanechnikovKernel(Kernel):
    """
    Epanechnikov kernel function.

    The Epanechnikov kernel decreases quadratically from 1 at the center to 0 at the edges.
    """

    def _apply(self, x: float) -> float:
        """
        Apply the Epanechnikov kernel function.

        Args:
            x (float): The Mahalanobis distance between two points.

        Returns:
            float: The kernel value, decreasing quadratically from 0.75 to 0.
        """
        return max(0, 1 - x**2) * 3 / 4


class GaussianKernel(Kernel):
    """
    Gaussian kernel function.

    The Gaussian kernel is defined as the standard normal distribution function.
    This kernel is continuous and smooth over the entire real line.
    """

    def _apply(self, x: float) -> float:
        """
        Apply the Gaussian kernel function.

        Args:
            x (float): The Mahalanobis distance between two points.

        Returns:
            float: The kernel value following the standard normal distribution.
        """
        return math.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)


class DeltaKernel(UniformKernel):
    """
    Delta kernel function.

    The delta kernel approximates the Dirac delta function.
    This kernel is used to represent an infinitely sharp peak at a single point 0.

    Implementation note:
        This kernel is defined as a uniform kernel with an extremely small bandwidth.
    """

    def __init__(self, dimension: int):
        """
        Initialize a delta kernel with the specified dimension.

        Args:
            dimension (int): The dimensionality of the kernel.
        """
        super().__init__(bandwidth=Bandwidth.build_delta(dimension))


class InfiniteKernel(UniformKernel):
    """
    Infinite kernel function.

    The infinite kernel represents a uniform distribution over the entire real line.

    Implementation note:
        This kernel is defined as a uniform kernel with an extremely large bandwidth.
    """

    def __init__(self, dimension: int):
        """
        Initialize an infinite kernel with the specified dimension.

        Args:
            dimension (int): The dimensionality of the kernel.
        """
        super().__init__(bandwidth=Bandwidth.build_infinite(dimension))


def create_default_kernel(df: pd.DataFrame) -> Kernel:
    """
    Create a default Gaussian kernel using Silverman's rule of thumb for bandwidth selection.

    Args:
        df (pd.DataFrame): The data used to compute the optimal bandwidth.
        factor (float): Scaling factor to apply to the Silverman bandwidth.

    Returns:
        Kernel: A GaussianKernel instance with bandwidth computed using Silverman's rule.
    """
    bandwidth = Bandwidth.reckon_silverman_bandwidth_from_data(df)

    return GaussianKernel(bandwidth)
