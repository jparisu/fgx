"""Tests for the GaussianKernel class."""

import math

import numpy as np
import pytest

from fgx.mathing.locating.kernelling.GaussianKernel import GaussianKernel
from fgx.mathing.locating.Locality import Locality


def test_gaussian_kernel_uses_constructor_bandwidth_for_scalar_points() -> None:
    """Ensure scalar points use the configured constructor bandwidth."""
    kernel = GaussianKernel(bandwidth=2.0)

    weight = kernel(1.0)

    assert weight == pytest.approx(math.exp(-0.125))


def test_gaussian_kernel_allows_call_time_bandwidth_override() -> None:
    """Ensure call-time bandwidth overrides the constructor default."""
    kernel = GaussianKernel(bandwidth=4.0)

    weight = kernel(1.0, bandwidth=1.0)

    assert weight == pytest.approx(math.exp(-0.5))


def test_gaussian_kernel_supports_row_wise_batches() -> None:
    """Ensure batches of point pairs are evaluated row by row."""
    kernel = GaussianKernel(bandwidth=1.0)

    weights = kernel(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[0.0, 0.0], [1.0, 3.0]]),
    )

    assert np.allclose(weights, np.array([1.0, math.exp(-2.0)]))


def test_gaussian_kernel_distance_reports_normalized_distance() -> None:
    """Ensure the distance helper returns the normalized distance before weighting."""
    kernel = GaussianKernel(bandwidth=np.array([2.0, 4.0]))

    distance = kernel.distance(np.array([2.0, 4.0]))

    assert distance == pytest.approx(math.sqrt(2.0))


def test_gaussian_kernel_requires_a_bandwidth() -> None:
    """Ensure calling a kernel without any bandwidth is rejected."""
    kernel = GaussianKernel()

    with pytest.raises(ValueError):
        kernel(1.0)


def test_gaussian_kernel_implements_the_locality_interface() -> None:
    """Ensure kernels expose the shared locality interface through apply and call."""
    kernel = GaussianKernel(bandwidth=1.0)

    assert isinstance(kernel, Locality)
    assert kernel.apply(1.0) == pytest.approx(kernel(1.0))
