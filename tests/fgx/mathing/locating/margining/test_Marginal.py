"""Tests for the Marginal class."""

import numpy as np
import pytest

from fgx.mathing.locating.Locality import Locality
from fgx.mathing.locating.margining.Marginal import Marginal
from fgx.mathing.locating.margining.MarginalLocality import MarginalLocality


def test_marginal_uses_the_constructor_locality_partition() -> None:
    """Ensure the stored marginal locality partition is used by default."""
    locality = MarginalLocality(bins=2, ranges=[(0.0, 2.0)])
    marginal = Marginal(locality=locality)

    assert marginal(0.2, 0.8) == pytest.approx(1.0)


def test_marginal_allows_call_time_locality_override() -> None:
    """Ensure call-time locality overrides the constructor locality."""
    stored = MarginalLocality(bins=2, ranges=[(0.0, 2.0)])
    override = MarginalLocality(edges=[[0.0, 0.5, 2.0]])
    marginal = Marginal(locality=stored)

    assert marginal(0.2, 0.8, locality=override) == pytest.approx(0.0)


def test_marginal_defaults_the_right_point_to_zero() -> None:
    """Ensure omitting the right point compares against the origin."""
    locality = MarginalLocality(bins=2, ranges=[(-1.0, 1.0)])
    marginal = Marginal(locality=locality)

    assert marginal(0.25) == pytest.approx(1.0)


def test_marginal_supports_batched_points() -> None:
    """Ensure batches of points produce batches of binary weights."""
    locality = MarginalLocality(bins=2, ranges=[(0.0, 2.0), (0.0, 2.0)])
    marginal = Marginal(locality=locality)

    weights = marginal(
        np.array([[0.2, 0.2], [1.2, 1.2]]),
        np.array([[0.8, 0.7], [1.8, 0.1]]),
    )

    assert np.array_equal(weights, np.array([1.0, 0.0]))


def test_marginal_requires_a_locality_partition() -> None:
    """Ensure marginal weights cannot be evaluated without a locality partition."""
    marginal = Marginal()

    with pytest.raises(ValueError):
        marginal(0.0, 0.0)


def test_marginal_implements_the_locality_interface() -> None:
    """Ensure marginals expose the shared locality interface through apply and call."""
    locality = MarginalLocality(bins=2, ranges=[(0.0, 2.0)])
    marginal = Marginal(locality=locality)

    assert isinstance(marginal, Locality)
    assert marginal.apply(0.2, 0.8) == pytest.approx(marginal(0.2, 0.8))
