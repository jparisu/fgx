"""A kernel density estimate: a smooth density built by placing a kernel on every sample."""

import numpy as np

from fgx.mathing.distributing.sampling import KDEDistribution
from fgx.mathing.localiting import silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel

samples = np.array([[0.5], [1.2], [1.4], [1.9], [2.5], [3.1]])
kernel = NormalizedGaussianKernel(Bandwidth.from_widths(silverman_bandwidth(samples)))
kde = KDEDistribution(samples, kernel)
print(kde.pdfs(np.array([0.5, 1.5, 2.5, 3.5])).round(3))
print(kde.mean().round(3), kde.variance().round(3))
