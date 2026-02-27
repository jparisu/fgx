from fgx.mathing.distributing.sampling import (
    DeltaWeightedSamplingDistribution,
    KernelWeightedSamplingDistribution,
    MarginalWeightedSamplingDistribution,
    SamplingDistribution,
    WeightedSamplingDistribution,
)


def test_sampling_init_exports() -> None:
    assert DeltaWeightedSamplingDistribution is not None
    assert KernelWeightedSamplingDistribution is not None
    assert MarginalWeightedSamplingDistribution is not None
    assert SamplingDistribution is not None
    assert WeightedSamplingDistribution is not None
