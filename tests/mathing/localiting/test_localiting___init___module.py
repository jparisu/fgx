from fgx.mathing.localiting import (
    CategoricalLocality,
    DeltaLocality,
    KernelLocality,
    Locality,
    MarginalDivision,
    MarginalLocality,
    MultidimensionalLocality,
    NonLocality,
    UniformLocality,
)


def test_localiting_init_exports() -> None:
    assert Locality is not None
    assert UniformLocality is not None
    assert NonLocality is not None
    assert KernelLocality is not None
    assert MarginalLocality is not None
    assert DeltaLocality is not None
    assert CategoricalLocality is not None
    assert MultidimensionalLocality is not None
    assert MarginalDivision is not None
