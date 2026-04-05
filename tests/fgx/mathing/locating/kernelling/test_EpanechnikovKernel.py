"""Tests for the EpanechnikovKernel class."""

import numpy as np
import pytest

from fgx.mathing.locating.kernelling.EpanechnikovKernel import EpanechnikovKernel


def test_epanechnikov_kernel_returns_one_at_zero_distance() -> None:
    """Ensure identical points receive the maximum Epanechnikov weight."""
    kernel = EpanechnikovKernel(bandwidth=1.0)

    assert kernel(0.0) == pytest.approx(1.0)


def test_epanechnikov_kernel_decays_inside_the_unit_radius() -> None:
    """Ensure points inside the support receive one minus the squared distance."""
    kernel = EpanechnikovKernel(bandwidth=2.0)

    assert kernel(1.0) == pytest.approx(0.75)


def test_epanechnikov_kernel_clips_points_outside_support() -> None:
    """Ensure distances outside the unit radius return zero locality."""
    kernel = EpanechnikovKernel(bandwidth=1.0)

    assert kernel(2.0) == pytest.approx(0.0)


def test_epanechnikov_kernel_supports_batched_inputs() -> None:
    """Ensure batched point pairs return batched Epanechnikov weights."""
    kernel = EpanechnikovKernel(bandwidth=np.array([2.0, 2.0]))

    weights = kernel(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[0.0, 0.0], [2.0, 1.0]]),
    )

    assert np.allclose(weights, np.array([1.0, 0.75]))
