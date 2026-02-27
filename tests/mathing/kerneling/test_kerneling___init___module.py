from fgx.mathing.kerneling import (
    Bandwidth,
    DeltaKernel,
    EpanechnikovKernel,
    GaussianKernel,
    InfiniteKernel,
    Kernel,
    TriangularKernel,
    UniformKernel,
    UnivariateKernel,
    create_default_kernel,
)


def test_kerneling_init_exports() -> None:
    assert Bandwidth is not None
    assert Kernel is not None
    assert UnivariateKernel is not None
    assert UniformKernel is not None
    assert TriangularKernel is not None
    assert EpanechnikovKernel is not None
    assert GaussianKernel is not None
    assert DeltaKernel is not None
    assert InfiniteKernel is not None
    assert create_default_kernel is not None
