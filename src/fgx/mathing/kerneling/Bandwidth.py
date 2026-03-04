"""Bandwidth matrix element for kernel density estimation."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from fgx.mathing.limits import EXTREME_BANDWIDTH_VALUE
from fgx.mathing.maths import reckon_silverman_bandwidth
from fgx.utilizing.decorating.cache import cache_method

"""Logger for the module."""
logger = logging.getLogger(__name__)


class Bandwidth:
    """
    Base class for bandwidth matrix element.

    A bandwidth is a NxN matrix that controls the smoothness of the kernel density estimation (KDE).
    It requires the following properties:

    1. Positive definite.
    2. Symmetric.
    3. Square NxN matrix for N-dimensional data.
    4. Non null determinant.

    This class provides an interface for efficient matrix computation and different bandwidth selection methods.
    """

    def __init__(self, matrix: np.ndarray):
        """
        Initialize a bandwidth with the given matrix.

        Args:
            matrix (np.ndarray): The bandwidth matrix. Must be a positive definite,
                symmetric, square NxN matrix with non-zero determinant.

        Raises:
            ValueError: If the matrix does not satisfy the bandwidth requirements.
        """

        self._matrix: np.ndarray = matrix

    def check(
        self,
        throw: bool = True,
    ) -> bool:
        matrix = self._matrix

        # Check is matrix
        if len(matrix.shape) != 2:
            if throw:
                raise ValueError("Bandwidth must be a matrix.")
            return False

        # Check matrix is square
        if matrix.shape[0] != matrix.shape[1]:
            if throw:
                raise ValueError("Bandwidth must be a square matrix.")
            return False

        # Check bandwidth is non negative
        if np.any(matrix < 0):
            if throw:
                raise ValueError("Bandwidth must be non negative definite.")
            return False

        # Check bandwidth is symmetric
        if not np.allclose(matrix, matrix.T):
            if throw:
                raise ValueError("Bandwidth must be symmetric.")
            return False

        # Check bandwidth has non null determinant
        determinant = np.linalg.det(matrix)
        if math.isclose(determinant, 0.0):
            if throw:
                raise ValueError("Bandwidth must have non null determinant.")
            return False

        return True

    def matrix(self) -> np.ndarray:
        """
        Get the bandwidth matrix.

        Returns:
            np.ndarray: The bandwidth matrix.
        """

        return self._matrix

    @cache_method
    def inverse(self) -> np.ndarray:
        """
        Get the inverse of the bandwidth matrix.

        The result is cached for efficiency on subsequent calls.

        Returns:
            np.ndarray: The inverse of the bandwidth matrix.

        Note:
            The inverse is computed once and cached for subsequent calls.
        """
        return np.linalg.inv(self._matrix)

    @cache_method
    def determinant(self) -> float:
        """
        Get the determinant of the bandwidth matrix.

        The result is cached for efficiency on subsequent calls.

        Returns:
            float: The determinant of the bandwidth matrix.

        Note:
            The determinant is computed once and cached for subsequent calls.
        """
        return np.linalg.det(self._matrix)

    ######################################################
    # Getter for bandwidth properties

    def dimension(self) -> int:
        """
        Get the dimension of the bandwidth matrix.

        Returns:
            int: The dimension of the bandwidth matrix (number of rows or columns).
        """
        return int(self._matrix.shape[0])

    def __len__(self) -> int:
        """
        Get the dimension of the bandwidth matrix.

        Returns:
            int: The dimension of the bandwidth matrix (number of rows or columns).
        """
        return self.dimension()

    def __getitem__(self, key: Any) -> float | np.ndarray:
        """
        Access elements of the bandwidth matrix using indexing.

        Args:
            key (int | tuple[int, int]): The index or indices to access.

        Returns:
            float | np.ndarray: The value(s) at the specified index/indices.
        """
        return self._matrix[key]

    ######################################################
    # Variance construction bandwidth methods

    @staticmethod
    def reckon_variance_bandwidth(sigma: np.ndarray, proportion: float = 1.0) -> Bandwidth:
        """
        Compute the variance bandwidth for multivariate data.

        Args:
            sigma (np.ndarray): Covariance matrix of the data.
            proportion (float): Scaling factor to apply to the variance.
                Defaults to 1.0 (no scaling).

        Returns:
            Bandwidth: The variance-based bandwidth matrix.
        """
        return Bandwidth(proportion * sigma)

    @staticmethod
    def reckon_variance_bandwidth_from_data(df: pd.DataFrame, proportion: float = 1.0) -> Bandwidth:
        """
        Compute the variance bandwidth from a pandas DataFrame.

        Args:
            df (pd.DataFrame): The data as a pandas DataFrame.
            proportion (float): Scaling factor to apply to the variance.
                Defaults to 1.0 (no scaling).

        Returns:
            Bandwidth: The variance-based bandwidth matrix computed from the data.
        """
        sigma = df.cov().to_numpy()
        return Bandwidth.reckon_variance_bandwidth(sigma, proportion)

    ######################################################
    # Silverman construction bandwidth methods

    @staticmethod
    def reckon_silverman_bandwidth(samples: int, sigma: np.ndarray, factor: float = 1.0) -> Bandwidth:
        """
        Compute the Silverman bandwidth for multivariate data.

        Silverman's rule of thumb provides an optimal bandwidth for kernel density
        estimation under certain assumptions.

        Args:
            samples (int): The number of data points in the dataset.
            sigma (np.ndarray): The standard deviation for each dimension of the data.
            factor (float): Scaling factor to apply to the Silverman bandwidth.

        Returns:
            Bandwidth: The Silverman bandwidth matrix.
        """

        dimension = sigma.shape[0]
        matrix = np.zeros((dimension, dimension))

        for i in range(dimension):
            matrix[i, i] = reckon_silverman_bandwidth(samples, sigma[i])

        logger.debug(f"Silverman bandwidth matrix computed from {samples} samples with std {sigma}: \n{matrix}")

        return Bandwidth(matrix).scale(factor)

    @staticmethod
    def reckon_silverman_bandwidth_from_data(df: pd.DataFrame, factor: float = 1.0) -> Bandwidth:
        """
        Compute the Silverman bandwidth from a pandas DataFrame.

        Args:
            df (pd.DataFrame): The data as a pandas DataFrame.
            factor (float): Scaling factor to apply to the Silverman bandwidth.

        Returns:
            Bandwidth: The Silverman bandwidth matrix computed from the data.
        """

        # If df is series, convert to dataframe
        if isinstance(df, pd.Series):
            df = df.to_frame()

        n = df.shape[0]
        sigma = df.std().to_numpy()

        return Bandwidth.reckon_silverman_bandwidth(samples=n, sigma=sigma, factor=factor)

    ###########################
    # Numpy matrix methods

    def __eq__(self, other: object) -> bool:
        """
        Check equality with another Bandwidth object.

        Args:
            other (object): The object to compare with.

        Returns:
            bool: True if the bandwidth matrices are equal, False otherwise.
        """
        if not isinstance(other, Bandwidth):
            return NotImplemented
        return bool(np.array_equal(self._matrix, other.matrix()))

    def __str__(self) -> str:
        """
        Return a string representation of the bandwidth matrix.

        Returns:
            str: String representation of the bandwidth matrix.
        """
        return str(self._matrix)

    ################################
    # Special bandwidth matrices construction

    def scale(self, factor: float) -> Bandwidth:
        """
        Scale the bandwidth matrix by a given factor.

        Args:
            factor (float): The scaling factor.

        Returns:
            Bandwidth: A new bandwidth matrix scaled by the given factor.
        """

        if factor is None or factor == 1.0:
            return self

        elif factor <= 0:
            raise ValueError("Scaling factor must be positive.")

        matrix = self._matrix * factor
        return Bandwidth(matrix)

    @staticmethod
    def build_identity(dimension: int) -> Bandwidth:
        """
        Build an identity bandwidth matrix of the given dimension.

        Args:
            dimension (int): The dimension of the identity matrix.

        Returns:
            Bandwidth: The identity bandwidth matrix.
        """

        matrix = np.eye(dimension)
        return Bandwidth(matrix)

    @staticmethod
    def build_univariate(h: float) -> Bandwidth:
        """
        Build a univariate bandwidth matrix with the given bandwidth value.

        Args:
            h (float): The bandwidth value for the single dimension.

        Returns:
            Bandwidth: A 1x1 bandwidth matrix.
        """
        matrix = np.array([[h]])
        return Bandwidth(matrix)

    @staticmethod
    def build_diagonal(diagonal: np.ndarray) -> Bandwidth:
        """
        Build a diagonal bandwidth matrix with the given diagonal elements.

        Args:
            diagonal (np.ndarray): The diagonal elements of the matrix.

        Returns:
            Bandwidth: The diagonal bandwidth matrix.
        """

        # Construct a diagonal matrix with values from the input array
        matrix = np.diag(diagonal)
        return Bandwidth(matrix)

    @staticmethod
    def build_delta(dimension: int) -> Bandwidth:
        """
        Build a delta bandwidth matrix representing an infinitely narrow distribution.

        This creates a diagonal matrix with extremely small values to approximate
        a Dirac delta function.

        Args:
            dimension (int): The dimension of the delta matrix.

        Returns:
            Bandwidth: The delta bandwidth matrix with infinitesimally small values.
        """

        return Bandwidth.build_diagonal(np.ones(dimension) / EXTREME_BANDWIDTH_VALUE)

    @staticmethod
    def build_infinite(dimension: int) -> Bandwidth:
        """
        Build an infinite bandwidth matrix representing an extremely wide distribution.

        This creates a diagonal matrix with extremely large values to approximate
        a uniform distribution over the entire space.

        Args:
            dimension (int): The dimension of the infinite matrix.

        Returns:
            Bandwidth: The infinite bandwidth matrix with extremely large values.
        """

        return Bandwidth.build_diagonal(np.ones(dimension) * EXTREME_BANDWIDTH_VALUE)
