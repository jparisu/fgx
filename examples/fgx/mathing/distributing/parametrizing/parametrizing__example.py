"""Distributions set by parameters: density, cumulative probability, moments and a sample."""

import numpy as np

from fgx.mathing.distributing.parametrizing import (
    ExponentialDistribution,
    GaussianDistribution,
    UniformDistribution,
)

x = np.array([0.0, 1.0, 2.0])
for distribution in (
    UniformDistribution(0.0, 2.0),
    GaussianDistribution(1.0, 0.25),
    ExponentialDistribution(1.0),
):
    print(type(distribution).__name__)
    print("  pdf     ", distribution.pdfs(x).round(3))
    print("  cdf     ", distribution.cdfs(x).round(3))
    print("  mean    ", distribution.mean(), " variance", distribution.variance())
    print("  sample  ", np.ravel(distribution.sample(3, rng=0)).round(3))
