"""Mathematical utilities for the fgx library."""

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

__all__ = ["RandomGenerator", *locating_public_api]
