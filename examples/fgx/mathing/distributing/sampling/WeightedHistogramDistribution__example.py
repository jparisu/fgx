"""A histogram where each sample counts with its own weight."""

import numpy as np

from fgx.mathing.distributing.sampling import WeightedHistogramDistribution
from fgx.mathing.localiting.marginalizing import MarginalLocality

samples = np.array([0.5, 1.2, 1.4, 1.9, 2.5, 3.1])
weights = np.array([3.0, 1.0, 1.0, 1.0, 0.0, 0.0])  # the first sample counts three times
bins = MarginalLocality([np.array([0.0, 1.0, 2.0, 3.0, 4.0])])
histogram = WeightedHistogramDistribution(samples, bins, weights)
print(histogram.pdfs(np.array([0.5, 1.5, 2.5, 3.5])).round(3))
print(histogram.mean().round(3))
