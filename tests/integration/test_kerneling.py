from __future__ import annotations

from math import isclose, sqrt

import numpy as np

from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    EpanechnikovKernel,
    GaussianKernel,
    Kernel,
    TriangularKernel,
    UniformKernel,
)


def test_kerneling_public_symbols_are_importable() -> None:
    assert Bandwidth.__name__ == "Bandwidth"
    assert Kernel.__name__ == "Kernel"
    assert GaussianKernel.__name__ == "GaussianKernel"
    assert EpanechnikovKernel.__name__ == "EpanechnikovKernel"
    assert UniformKernel.__name__ == "UniformKernel"
    assert TriangularKernel.__name__ == "TriangularKernel"


def test_kerneling_workflow_uses_shared_bandwidth_across_kernels() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.0, 4.0]))
    point1 = np.array([0.0, 0.0])
    point2 = np.array([1.0, 2.0])

    gaussian = GaussianKernel(bandwidth)
    epanechnikov = EpanechnikovKernel(bandwidth)
    uniform = UniformKernel(bandwidth)
    triangular = TriangularKernel(bandwidth)

    distance = sqrt(2.0)

    assert gaussian(point1, point2) > 0.0
    assert isclose(epanechnikov(point1, point2), 0.0)
    assert isclose(uniform(point1, point2), 0.0)
    assert isclose(triangular(point1, point2), 0.0)
    assert distance > 1.0
