import numpy as np
import pytest

from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.Kernel import Kernel


class DummyKernel(Kernel):
    def _apply(self, x: float) -> float:
        return 1.0


class DummyKernelUsesDistance(Kernel):
    def _apply(self, x: float) -> float:
        return float(x)


def test_kernel_methods_with_bandwidth() -> None:
    bw = Bandwidth.build_univariate(2.0)
    k = DummyKernel(bandwidth=bw)

    assert k.bandwidth() is bw
    assert k.dimension() == 1

    k2 = DummyKernel()
    k2.set_bandwidth(bw)
    assert k2.bandwidth() is bw

    value = k.apply(np.array([0.0]), np.array([1.0]))
    expected = 1.0 / np.sqrt(bw.determinant())
    assert value == pytest.approx(expected)

    assert k(np.array([0.0]), np.array([1.0])) == pytest.approx(value)
    assert "DummyKernel" in str(k)
    assert k.maximum() == pytest.approx(expected)


def test_kernel_apply_paths_and_errors() -> None:
    k = DummyKernel()
    with pytest.raises(ValueError, match="Bandwidth must be provided"):
        k.apply(np.array([0.0]), np.array([1.0]))

    bw = Bandwidth.build_univariate(1.0)
    d = DummyKernelUsesDistance(bw)
    val = d.apply(np.array([2.0]), np.array([1.0]))
    assert val >= 0

    d_no_bw = DummyKernelUsesDistance()
    with pytest.raises(ValueError, match="not set"):
        d_no_bw.maximum()
