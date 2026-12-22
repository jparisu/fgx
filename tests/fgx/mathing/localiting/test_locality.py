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


# ---------------------------------------------------------------------------
# localities (base implementation loops over the rows)
# ---------------------------------------------------------------------------


class DistanceLocality(Locality):
    """Concrete locality relying on the base ``localities`` implementation."""

    def locality(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return float(1.0 / (1.0 + np.sum(np.abs(np.asarray(point1) - np.asarray(point2)))))

    def max_locality(self) -> float:
        return 1.0


def test_base_localities_match_scalar_locality_per_row() -> None:
    locality = DistanceLocality()
    point = np.array([0.5, -1.0])
    references = np.array([[0.0, 0.0], [0.5, -1.0], [3.0, 2.0]])

    expected = [locality.locality(point, row) for row in references]

    assert np.allclose(locality.localities(point, references), expected)


def test_base_localities_return_float_array_of_row_count() -> None:
    result = ConcreteLocality().localities(np.array([1.0]), np.array([[1.0], [2.0], [3.0]]))

    assert result.dtype == float
    assert np.array_equal(result, [2.0, 3.0, 4.0])


def test_base_localities_with_empty_references_return_empty_array() -> None:
    result = DistanceLocality().localities(np.array([1.0, 2.0]), np.empty((0, 2)))

    assert result.shape == (0,)


def test_base_localities_reject_mismatched_references() -> None:
    with pytest.raises(ValueError):
        DistanceLocality().localities(np.array([1.0, 2.0]), np.ones((3, 3)))


@pytest.mark.parametrize(
    "locality_factory",
    [
        lambda dimension: UniformLocality(0.25),
        lambda dimension: DeltaLocality(0.5),
        lambda dimension: GaussianKernel(_bandwidth_for_dimension(dimension)),
        lambda dimension: EpanechnikovKernel(_bandwidth_for_dimension(dimension)),
    ],
)
def test_concrete_localities_match_their_scalar_locality(
    locality_factory: callable[[int], Locality],
) -> None:
    references = np.array([[0.0, 0.0], [0.3, 0.4], [1.0, 2.0], [-2.0, 0.5]])
    point = np.array([0.0, 0.1])
    locality = locality_factory(2)

    expected = [locality.locality(point, row) for row in references]

    assert np.allclose(locality.localities(point, references), expected)


# ---------------------------------------------------------------------------
# dimension
# ---------------------------------------------------------------------------


def test_dimension_of_a_generic_locality_is_unknown() -> None:
    assert ConcreteLocality().dimension is None
    assert UniformLocality().dimension is None
    assert DeltaLocality().dimension is None


def test_dimension_of_a_kernel_is_its_bandwidth_size() -> None:
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.ones(3)))

    assert kernel.dimension == 3


def test_dimension_of_a_one_dimensional_kernel_edge_case() -> None:
    assert EpanechnikovKernel(Bandwidth.from_value(2.0)).dimension == 1
