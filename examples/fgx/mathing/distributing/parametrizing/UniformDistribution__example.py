"""A uniform distribution: the same density everywhere between two bounds, zero outside."""

import numpy as np

from fgx.mathing.distributing.parametrizing import UniformDistribution

uniform = UniformDistribution(0.0, 4.0)
print(uniform.pdfs(np.array([-1.0, 1.0, 3.0, 5.0])))  # 1/4 inside, 0 outside
print(uniform.cdfs(np.array([0.0, 1.0, 4.0])))
print(uniform.mean(), uniform.variance())
print(UniformDistribution.from_samples(np.array([2.0, 3.5, 2.7])).mean())  # bounds: min and max
