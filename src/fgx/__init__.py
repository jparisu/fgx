"""Top-level package for the fgx library."""

from fgx.mathing import (
    Bandwidth,
    Distribution,
    EpanechnikovKernel,
    ExponentialDistribution,
    GaussianKernel,
    HistogramDistribution,
    KDEDistribution,
    Kernel,
    Locality,
    Marginal,
    MarginalLocality,
    NormalDistribution,
    ParametricDistribution,
    RandomGenerator,
    SamplingDistribution,
    UniformDistribution,
    WeightedHistogramDistribution,
    WeightedKDEDistribution,
)
from fgx.mathing import (
    __all__ as mathing_public_api,
)

__all__ = list(mathing_public_api)
