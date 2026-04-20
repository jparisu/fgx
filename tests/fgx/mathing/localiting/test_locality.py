from __future__ import annotations

from abc import ABC

import numpy as np
import pytest

from fgx.mathing.localiting import Locality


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

