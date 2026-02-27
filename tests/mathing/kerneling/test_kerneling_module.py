import numpy as np
import pandas as pd
import pytest

from fgx.mathing.kerneling.kerneling import (
    DeltaKernel,
    EpanechnikovKernel,
    GaussianKernel,
    InfiniteKernel,
    TriangularKernel,
    UniformKernel,
    UnivariateKernel,
    create_default_kernel,
)


class ConcreteUnivariateKernel(UnivariateKernel):
    def _apply(self, x: float) -> float:
        return 1.0 if abs(float(x)) <= 1.0 else 0.0


def test_univariate_kernel_methods() -> None:
    k = ConcreteUnivariateKernel(bandwidth=2.0)
    assert k.dimension() == 1
    val = k.univariate_apply(0.0, 0.5)
    assert val >= 0

    val2 = k.univariate_apply(0.0, 0.5, bandwidth=1.5)
    assert val2 >= 0


def test_kernel_subclass_apply_functions() -> None:
    u = UniformKernel()
    t = TriangularKernel()
    e = EpanechnikovKernel()
    g = GaussianKernel()

    assert u._apply(0.5) == 0.5
    assert u._apply(2.0) == 0

    assert t._apply(0.2) == pytest.approx(0.8)
    assert t._apply(2.0) == 0

    assert e._apply(0.0) == pytest.approx(0.75)
    assert e._apply(2.0) == 0

    assert g._apply(0.0) == pytest.approx(1.0 / np.sqrt(2 * np.pi))


def test_delta_and_infinite_kernel_constructors() -> None:
    dk = DeltaKernel(dimension=2)
    ik = InfiniteKernel(dimension=2)

    assert dk.bandwidth() is not None
    assert ik.bandwidth() is not None
    assert dk.dimension() == 2
    assert ik.dimension() == 2


def test_create_default_kernel() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    k = create_default_kernel(df)
    assert isinstance(k, GaussianKernel)
    assert k.bandwidth() is not None
