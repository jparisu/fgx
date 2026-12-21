"""An exponential distribution: waiting times with a constant rate."""

import numpy as np

from fgx.mathing.distributing.parametrizing import ExponentialDistribution

waiting = ExponentialDistribution(2.0)  # rate 2: a mean wait of 0.5
print(waiting.pdfs(np.array([0.0, 0.5, 1.0])).round(3))
print(waiting.cdfs(np.array([0.5, 1.0])).round(3))  # chance of waiting less than 0.5 and 1
print(waiting.mean(), waiting.variance())
