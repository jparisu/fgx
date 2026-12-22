"""A histogram as a distribution: the density of each bin is its share of the samples."""

import numpy as np

from fgx.mathing.distributing.sampling import HistogramDistribution
from fgx.mathing.localiting.marginalizing import MarginalLocality

samples = np.array([0.5, 1.2, 1.4, 1.9, 2.5, 3.1])
bins = MarginalLocality([np.array([0.0, 1.0, 2.0, 3.0, 4.0])])
histogram = HistogramDistribution(samples, bins)
print(histogram.pdfs(np.array([0.5, 1.5, 2.5, 3.5])).round(3))  # 1, 3, 1 and 1 of 6 samples
print(histogram.mean().round(3))
