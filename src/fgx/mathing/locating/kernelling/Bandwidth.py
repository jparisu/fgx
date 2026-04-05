"""Bandwidth representations for kernel locality calculations."""

from __future__ import annotations

from typing import cast

# pylint: disable=invalid-name
import numpy as np
from numpy.typing import ArrayLike, NDArray


class Bandwidth:
    """Represent scalar, diagonal, or full-matrix bandwidth definitions."""

    def __init__(self, value: float | ArrayLike) -> None:
        """Store and validate a bandwidth definition.

        Args:
            value: Scalar, per-feature vector, or full square matrix bandwidth.

        Raises:
            ValueError: If the bandwidth is empty, non-positive, or invalid.
        """
        array_value = np.asarray(value, dtype=float)
        self._value = array_value
        self._inverse: NDArray[np.float64] | None = None
        self._dimension = self._validate_value(array_value)

    @property
    def value(self) -> NDArray[np.float64]:
        """Return the normalized bandwidth representation.

        Returns:
            The stored bandwidth as a NumPy array.
        """
        return self._value

    @staticmethod
    def silverman(
        sample_size: int | None = None,
        sigma: float | ArrayLike | None = None,
        values: ArrayLike | object | None = None,
    ) -> Bandwidth:
        """Return a Silverman rule-of-thumb bandwidth.

        Args:
            sample_size: Number of observed samples.
            sigma: Standard deviation per feature.
            values: Sample values as a NumPy-like array or pandas DataFrame.

        Returns:
            A bandwidth scaled by Silverman's default factor.

        Raises:
            ValueError: If the inputs are missing or incompatible.
        """
        if values is not None:
            sample_values = Bandwidth._coerce_sample_values(values)
            if sample_values.ndim == 1:
                sample_size = int(sample_values.shape[0])
                sigma = float(np.std(sample_values, ddof=0))
            else:
                sample_size = int(sample_values.shape[0])
                sigma = np.std(sample_values, axis=0, ddof=0)

        if sample_size is None or sigma is None:
            raise ValueError("Silverman bandwidth requires either sample values or both sample_size and sigma.")

        if sample_size <= 0:
            raise ValueError("Silverman bandwidth requires a strictly positive sample_size.")

        sigma_array = np.asarray(sigma, dtype=float)
        if sigma_array.ndim > 1:
            raise ValueError("Silverman bandwidth only accepts scalar or per-feature standard deviations.")

        dimension = 1 if sigma_array.ndim == 0 else int(sigma_array.shape[0])
        factor = (4.0 / (sample_size * (dimension + 2))) ** (1.0 / (dimension + 4))
        return Bandwidth(factor * sigma_array)

    def normalized_distance(self, difference: ArrayLike) -> NDArray[np.float64]:
        """Return the normalized distance induced by the bandwidth.

        Args:
            difference: Point differences whose final axis represents features.

        Returns:
            The normalized distance for each provided point difference.
        """
        if self._value.ndim == 0:
            delta = np.asarray(difference, dtype=float)
            scaled = delta / float(self._value)
            if scaled.ndim == 0:
                return np.abs(scaled)
            return np.linalg.norm(scaled, axis=-1)

        delta = self._coerce_feature_array(difference, expected_dimension=self._dimension)

        if self._value.ndim == 1:
            scaled = delta / self._value
            return np.linalg.norm(scaled, axis=-1)

        if self._inverse is None:
            raise AssertionError("Matrix bandwidths must define an inverse matrix.")

        matrix_delta = np.atleast_1d(delta)
        transformed = matrix_delta @ self._inverse
        quadratic = np.sum(transformed * matrix_delta, axis=-1)
        return np.sqrt(np.clip(quadratic, a_min=0.0, a_max=None))

    @staticmethod
    def _coerce_feature_array(
        difference: ArrayLike,
        expected_dimension: int,
    ) -> NDArray[np.float64]:
        """Convert a point difference into a floating NumPy array.

        Args:
            difference: Point difference to normalize.
            expected_dimension: Required size of the feature axis.

        Returns:
            The difference expressed as a NumPy array.

        Raises:
            ValueError: If the feature dimension is incompatible.
        """
        array_difference = np.asarray(difference, dtype=float)

        if array_difference.ndim == 0:
            if expected_dimension != 1:
                raise ValueError("Scalar differences require a one-dimensional bandwidth.")
            return array_difference

        if array_difference.shape[-1] != expected_dimension:
            raise ValueError(
                f"Expected point differences with {expected_dimension} features, "
                f"received shape {array_difference.shape}."
            )

        return array_difference

    @staticmethod
    def _coerce_sample_values(values: ArrayLike | object) -> NDArray[np.float64]:
        """Convert sample values into a numeric NumPy array.

        Args:
            values: NumPy-like values or a pandas DataFrame.

        Returns:
            The sample values as a one- or two-dimensional array.

        Raises:
            ValueError: If the sample values are empty or have more than two dimensions.
        """
        if hasattr(values, "to_numpy"):
            array_values = np.asarray(values.to_numpy(dtype=float), dtype=float)
        else:
            array_values = np.asarray(values, dtype=float)

        if array_values.ndim == 0 or array_values.size == 0:
            raise ValueError("Silverman bandwidth values must contain at least one sample.")

        if array_values.ndim > 2:
            raise ValueError("Silverman bandwidth values must be one- or two-dimensional.")

        return array_values

    def _validate_value(self, value: NDArray[np.float64]) -> int:
        """Validate the stored bandwidth and return its feature dimension.

        Args:
            value: Bandwidth array to validate.

        Returns:
            The associated feature dimension.

        Raises:
            ValueError: If the bandwidth definition is invalid.
        """
        if value.ndim > 2:
            raise ValueError("Bandwidth must be a scalar, a vector, or a square matrix.")

        if value.ndim == 0:
            if float(value) <= 0.0:
                raise ValueError("Scalar bandwidth values must be strictly positive.")
            return 1

        if value.size == 0:
            raise ValueError("Bandwidth definitions cannot be empty.")

        if value.ndim == 1:
            if np.any(value <= 0.0):
                raise ValueError("Vector bandwidth entries must be strictly positive.")
            return int(value.shape[0])

        if value.shape[0] != value.shape[1]:
            raise ValueError("Matrix bandwidth definitions must be square.")

        if not np.allclose(value, value.T):
            raise ValueError("Matrix bandwidth definitions must be symmetric.")

        try:
            np.linalg.cholesky(value)
        except np.linalg.LinAlgError as error:
            raise ValueError("Matrix bandwidth definitions must be positive definite.") from error

        self._inverse = cast(NDArray[np.float64], np.linalg.inv(value))
        return int(value.shape[0])
