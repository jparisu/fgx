"""A kernel density estimate where each sample counts with its own weight."""

import numpy as np

from fgx.mathing.distributing.sampling import KDEDistribution, WeightedKDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel

samples = np.array([[0.0], [1.0], [4.0], [5.0]])
kernel = NormalizedGaussianKernel(Bandwidth.from_widths(np.array([0.8])))
weights = np.array([1.0, 1.0, 0.1, 0.1])  # the right pair barely counts
x = np.array([0.5, 4.5])
print(KDEDistribution(samples, kernel).pdfs(x).round(3))
print(WeightedKDEDistribution(samples, kernel, weights).pdfs(x).round(3))
