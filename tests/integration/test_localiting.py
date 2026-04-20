from __future__ import annotations

import numpy as np

from fgx.mathing.localiting import DeltaLocality, Locality, UniformLocality


def test_public_symbols_are_importable_from_localiting() -> None:
    assert Locality.__name__ == "Locality"
    assert UniformLocality.__name__ == "UniformLocality"
    assert DeltaLocality.__name__ == "DeltaLocality"


def test_concrete_localities_work_through_public_module_api() -> None:
    uniform = UniformLocality(0.2)
    delta = DeltaLocality(0.25)
    point1 = np.array([0.0, 0.0])
    point2 = np.array([0.1, 0.1])
    point3 = np.array([1.0, 1.0])

    assert uniform(point1, point3) == 0.2
    assert uniform.max_locality() == 0.2
    assert uniform.min_locality() == 0.2
    assert delta(point1, point2) == 1.0
    assert delta(point1, point3) == 0.0
    assert delta.max_locality() == 1.0
    assert delta.min_locality() == 0.0
