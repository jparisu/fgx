"""Tests for bandwidth handling in locating kernels."""

import math

import numpy as np
import pandas as pd
import pytest

from fgx.mathing.locating.kernelling.Bandwidth import Bandwidth


def test_scalar_bandwidth_scales_multivariate_distances_isotropically() -> None:
    """Ensure a scalar bandwidth applies the same scale to all features."""
    bandwidth = Bandwidth(2.0)

    distance = bandwidth.normalized_distance(np.array([3.0, 4.0]))

    assert distance == pytest.approx(2.5)


def test_vector_bandwidth_scales_each_feature_independently() -> None:
    """Ensure a vector bandwidth acts like a diagonal scale matrix."""
    bandwidth = Bandwidth(np.array([3.0, 4.0]))

    distance = bandwidth.normalized_distance(np.array([3.0, 4.0]))

    assert distance == pytest.approx(math.sqrt(2.0))


def test_matrix_bandwidth_uses_the_inverse_quadratic_form() -> None:
    """Ensure a matrix bandwidth computes a full covariance-style distance."""
    bandwidth = Bandwidth(np.array([[4.0, 0.0], [0.0, 9.0]]))

    distance = bandwidth.normalized_distance(np.array([2.0, 3.0]))

    assert distance == pytest.approx(math.sqrt(2.0))


def test_bandwidth_supports_broadcast_batches_of_point_differences() -> None:
    """Ensure normalized distances are computed row-wise for broadcast batches."""
    bandwidth = Bandwidth(np.array([2.0, 4.0]))

    distances = bandwidth.normalized_distance(np.array([[2.0, 4.0], [0.0, 4.0]]))

    assert np.allclose(distances, np.array([math.sqrt(2.0), 1.0]))


def test_bandwidth_rejects_non_positive_scales() -> None:
    """Ensure bandwidth definitions require strictly positive scales."""
    with pytest.raises(ValueError):
        Bandwidth(np.array([1.0, 0.0]))


def test_bandwidth_rejects_non_square_matrices() -> None:
    """Ensure matrix bandwidth definitions must be square."""
    with pytest.raises(ValueError):
        Bandwidth(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))


def test_silverman_bandwidth_supports_explicit_sample_size_and_sigma() -> None:
    """Ensure Silverman's rule can be built from sample size and standard deviation."""
    bandwidth = Bandwidth.silverman(sample_size=25, sigma=2.0)

    expected = (4.0 / (25.0 * 3.0)) ** (1.0 / 5.0) * 2.0

    assert bandwidth.value == pytest.approx(expected)


def test_silverman_bandwidth_supports_numpy_samples() -> None:
    """Ensure Silverman's rule can infer a univariate bandwidth from NumPy samples."""
    values = np.array([1.0, 2.0, 3.0, 4.0])

    bandwidth = Bandwidth.silverman(values=values)

    expected = (4.0 / (4.0 * 3.0)) ** (1.0 / 5.0) * np.std(values, ddof=0)

    assert bandwidth.value == pytest.approx(expected)


def test_silverman_bandwidth_supports_pandas_dataframes() -> None:
    """Ensure Silverman's rule computes per-feature bandwidths from tabular samples."""
    values = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})

    bandwidth = Bandwidth.silverman(values=values)

    expected = (4.0 / (3.0 * 4.0)) ** (1.0 / 6.0) * np.std(
        values.to_numpy(dtype=float),
        axis=0,
        ddof=0,
    )

    assert np.allclose(bandwidth.value, expected)


def test_silverman_bandwidth_requires_enough_information() -> None:
    """Ensure Silverman's rule rejects missing size and dispersion inputs."""
    with pytest.raises(ValueError):
        Bandwidth.silverman(sample_size=10)
