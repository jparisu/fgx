"""Mathematical utilities for the fgx library."""

from fgx.mathing.distributing import (
    Distribution,
    ExponentialDistribution,
    HistogramDistribution,
    KDEDistribution,
    NormalDistribution,
    ParametricDistribution,
    SamplingDistribution,
    UniformDistribution,
    WeightedHistogramDistribution,
    WeightedKDEDistribution,
)
from fgx.mathing.distributing import (
    __all__ as distributing_public_api,
)
from fgx.mathing.locating import (
    Bandwidth,
    EpanechnikovKernel,
    GaussianKernel,
    Kernel,
    Locality,
    Marginal,
    MarginalLocality,
)
from fgx.mathing.locating import (
    __all__ as locating_public_api,
)
from fgx.mathing.randoming.RandomGenerator import RandomGenerator

__all__ = ["RandomGenerator", *locating_public_api, *distributing_public_api]
