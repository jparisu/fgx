"""Distributions fitted to data: a histogram and a kernel density estimate, weighted or not."""

import numpy as np

from fgx.mathing.distributing.sampling import (
    HistogramDistribution,
    KDEDistribution,
    WeightedKDEDistribution,
)
from fgx.mathing.localiting import silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.mathing.randoming import RandomGenerator

samples = RandomGenerator(0).normal(5.0, 1.5, 200)
bins = MarginalLocality([np.linspace(-1.0, 11.0, 13)])
kernel = NormalizedGaussianKernel(
    Bandwidth.from_widths(silverman_bandwidth(samples.reshape(-1, 1)))
)
weights = np.where(samples < 5.0, 1.0, 0.2)  # values below 5 count five times more

x = np.array([3.0, 5.0, 7.0])
for name, distribution in [
    ("histogram", HistogramDistribution(samples, bins)),
    ("KDE", KDEDistribution(samples, kernel)),
    ("weighted KDE", WeightedKDEDistribution(samples, kernel, weights)),
]:
    print(f"{name:13} pdf {distribution.pdfs(x).round(3)}  mean {distribution.mean().round(3)}")
