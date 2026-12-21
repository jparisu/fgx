"""Four localities weigh the same values against one reference: equally, by bin, by distance."""

import numpy as np

from fgx.mathing.localiting import DeltaLocality, UniformLocality, silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality
from fgx.mathing.randoming import RandomGenerator

data = RandomGenerator(0).normal(5.0, 2.0, 100).reshape(-1, 1)
localities = {
    "uniform": UniformLocality(),
    "marginal": MarginalLocality(BinLimits.from_silverman_bins(data)),
    "kernel": NormalizedGaussianKernel(Bandwidth.from_widths(silverman_bandwidth(data))),
    "delta": DeltaLocality(),
}

reference = np.array([5.5])
values = np.array([[5.5], [5.8], [7.0]])  # the same value, the same bin, another bin
for name, locality in localities.items():
    print(f"{name:9}", locality.localities(reference, values).round(3))
