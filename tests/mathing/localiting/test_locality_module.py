import numpy as np
import pytest

from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.Kernel import Kernel
from fgx.mathing.kerneling.kerneling import GaussianKernel
from fgx.mathing.localiting.locality import (
    CategoricalLocality,
    DeltaLocality,
    KernelLocality,
    Locality,
    MarginalLocality,
    MultidimensionalLocality,
    NonLocality,
    UniformLocality,
)
from fgx.mathing.localiting.MarginalDivision import MarginalDivision


class DummyLocality(Locality):
    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        return 0.25


class DummyKernelNoBw(Kernel):
    def _apply(self, x: float) -> float:
        return 1.0


def test_locality_base_and_subclasses_methods() -> None:
    with pytest.raises(TypeError):
        Locality()  # type: ignore[abstract]

    base = DummyLocality()
    assert base.dimension_supported() == -1
    assert base.max() == 1.0
    assert base.reckon(np.array([0.0]), np.array([1.0])) == 0.25

    assert UniformLocality()(np.array([1]), np.array([2])) == 1.0
    assert NonLocality()(np.array([1]), np.array([2])) == 0.0

    dk = DeltaLocality(threshold=0.5)
    assert dk(np.array([0.0]), np.array([0.1])) == 1.0
    assert dk(np.array([0.0]), np.array([2.0])) == 0.0

    ck = CategoricalLocality(w=0.3)
    assert ck(np.array([1]), np.array([1])) == 1.0
    assert ck(np.array([1]), np.array([2])) == 0.3

    mk = MultidimensionalLocality([UniformLocality(), NonLocality()])
    assert mk(np.array([1, 2]), np.array([1, 3])) == 0.0
    assert mk.dimension_supported() == 2


def test_kernel_and_marginal_locality_methods() -> None:
    kernel_with_bw = GaussianKernel(Bandwidth.build_univariate(1.0))
    kl = KernelLocality(kernel_with_bw)
    assert kl(np.array([0.0]), np.array([0.0])) > 0
    assert kl.max() > 0

    kernel_no_bw = DummyKernelNoBw()
    kl2 = KernelLocality(kernel_no_bw)
    assert kl2.max() == 1.0

    div = MarginalDivision.from_bins(2, 0.0, 2.0)
    ml = MarginalLocality(div)
    assert ml(np.array([0.2]), np.array([0.8])) == 1.0
    assert ml(np.array([0.2]), np.array([1.8])) == 0.0
