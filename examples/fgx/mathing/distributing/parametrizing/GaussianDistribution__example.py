"""A Gaussian distribution, set by its mean and variance or fitted to samples."""

import numpy as np

from fgx.mathing.distributing.parametrizing import GaussianDistribution

gaussian = GaussianDistribution(1.0, 0.25)  # mean 1, standard deviation 0.5
print(gaussian.pdfs(np.array([0.0, 1.0, 2.0])).round(3))
print(gaussian.cdfs(np.array([0.0, 1.0, 2.0])).round(3))
print(gaussian.sample(4, rng=0).ravel().round(3))
fitted = GaussianDistribution.from_samples(gaussian.sample(1000, rng=1))
print(fitted.mean().round(2), fitted.variance().round(2))  # close to 1 and 0.25
