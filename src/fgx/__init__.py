"""Top-level package for the fgx library."""

from fgx.mathing import (
    Bandwidth,
    EpanechnikovKernel,
    GaussianKernel,
    Kernel,
    Locality,
    Marginal,
    MarginalLocality,
    RandomGenerator,
)
from fgx.mathing import (
    __all__ as mathing_public_api,
)

__all__ = list(mathing_public_api)
