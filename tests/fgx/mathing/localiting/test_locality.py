from __future__ import annotations

from abc import ABC

import numpy as np
import pytest

from fgx.mathing.localiting import DeltaLocality, Locality, UniformLocality
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    EpanechnikovKernel,
    GaussianKernel,
    TriangularKernel,
    UniformKernel,
)


class ConcreteLocality(Locality):
    def locality(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return float(np.sum(point1) + np.sum(point2))

    def max_locality(self) -> float:
        return 10.0


def test_locality_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        Locality()


def test_locality_is_abstract_base_class() -> None:
    assert issubclass(Locality, ABC)


def test_apply_alias_returns_locality_result() -> None:
    locality = ConcreteLocality()
    point1 = np.array([1.0, 2.0])
    point2 = np.array([3.0, 4.0])

    assert locality.apply(point1, point2) == locality.locality(point1, point2)


def test_call_alias_returns_locality_result() -> None:
    locality = ConcreteLocality()
    point1 = np.array([0.5, 1.5])
    point2 = np.array([2.5, 3.5])

    assert locality(point1, point2) == locality.locality(point1, point2)


def test_min_locality_defaults_to_zero() -> None:
    assert ConcreteLocality().min_locality() == 0.0


def test_apply_supports_multidimensional_points() -> None:
    locality = ConcreteLocality()
    point1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    point2 = np.array([[5.0, 6.0], [7.0, 8.0]])

    assert locality.apply(point1, point2) == 36.0


@pytest.mark.parametrize(
    "locality_factory",
    [
        lambda dimension: UniformLocality(0.25),
        lambda dimension: DeltaLocality(0.1),
        lambda dimension: GaussianKernel(_bandwidth_for_dimension(dimension)),
        lambda dimension: EpanechnikovKernel(_bandwidth_for_dimension(dimension)),
        lambda dimension: UniformKernel(_bandwidth_for_dimension(dimension)),
        lambda dimension: TriangularKernel(_bandwidth_for_dimension(dimension)),
    ],
)
def test_concrete_locality_subclasses_max_locality_matches_identical_points(
    locality_factory: callable[[int], Locality],
) -> None:
    points = [
        np.array([1.0]),
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0, 3.0]),
    ]

    for point in points:
        locality = locality_factory(point.size)

        assert locality.max_locality() == pytest.approx(locality.locality(point, point))


def _bandwidth_for_dimension(dimension: int) -> Bandwidth:
    """Return a positive diagonal bandwidth matching the requested dimension."""
    return Bandwidth.from_diagonal(np.arange(1.0, dimension + 1.0))
