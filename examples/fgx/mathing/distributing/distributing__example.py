"""Every distribution answers the same calls, whether set by parameters or fitted to data."""

import numpy as np

from fgx.mathing.distributing.parametrizing import GaussianDistribution
from fgx.mathing.distributing.sampling import KDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel

samples = GaussianDistribution(0.0, 1.0).sample(500, rng=0)
kernel = NormalizedGaussianKernel(Bandwidth.from_widths(np.array([0.3])))
for distribution in (GaussianDistribution(0.0, 1.0), KDEDistribution(samples, kernel)):
    print(type(distribution).__name__)
    print("  pdf(0) ", round(distribution.pdf(np.array([0.0])), 3))
    print("  cdf(0) ", round(distribution.cdf(np.array([0.0])), 3))
    print("  mean   ", distribution.mean().round(3), " variance", distribution.variance().round(3))
