"""Tests for the MarginalLocality class."""

import numpy as np
import pytest

from fgx.mathing.locating.margining.MarginalLocality import MarginalLocality


def test_equal_width_locality_locates_points_from_ranges_and_bin_counts() -> None:
    """Ensure equal-width bins are derived from ranges and counts."""
    locality = MarginalLocality(bins=[2, 3], ranges=[(0.0, 2.0), (0.0, 3.0)])

    location = locality.locate(np.array([0.4, 2.1]))

    assert np.array_equal(location, np.array([0, 2]))


def test_custom_edges_allow_non_uniform_bins() -> None:
    """Ensure explicit per-dimension edges define the bin partition."""
    locality = MarginalLocality(edges=[[0.0, 1.0, 3.0], [0.0, 5.0, 10.0]])

    location = locality.locate(np.array([2.5, 1.0]))

    assert np.array_equal(location, np.array([1, 0]))


def test_locate_marks_points_outside_the_partition() -> None:
    """Ensure out-of-range points are marked with a negative bin index."""
    locality = MarginalLocality(bins=2, ranges=[(0.0, 1.0)])

    location = locality.locate(np.array([1.5]))

    assert np.array_equal(location, np.array([-1]))


def test_shares_bin_returns_false_when_points_fall_in_different_bins() -> None:
    """Ensure marginal locality distinguishes different bins."""
    locality = MarginalLocality(bins=2, ranges=[(0.0, 2.0), (0.0, 2.0)])

    assert locality.shares_bin(np.array([0.2, 0.2]), np.array([1.8, 0.2])) is False


def test_shares_bin_supports_batches_of_points() -> None:
    """Ensure batched points return a batched same-bin mask."""
    locality = MarginalLocality(bins=2, ranges=[(0.0, 2.0), (0.0, 2.0)])

    mask = locality.shares_bin(
        np.array([[0.2, 0.2], [1.2, 1.2]]),
        np.array([[0.8, 0.7], [1.8, 0.1]]),
    )

    assert np.array_equal(mask, np.array([True, False]))


def test_locality_requires_ranges_or_edges() -> None:
    """Ensure a locality partition cannot be built without any bin definition."""
    with pytest.raises(ValueError):
        MarginalLocality()
