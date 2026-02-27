from fgx.mathing.distributing.parametric import KernelDensityDistribution, NormalDistribution, UniformDistribution


def test_parametric_init_exports() -> None:
    assert KernelDensityDistribution is not None
    assert NormalDistribution is not None
    assert UniformDistribution is not None
