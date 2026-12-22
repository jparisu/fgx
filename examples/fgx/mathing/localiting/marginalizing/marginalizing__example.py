"""Bins as a locality: values in one bin are close; smoothness sets the weight across bins."""

import numpy as np

from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality

bins = BinLimits([np.array([0.0, 2.0, 4.0, 6.0])])
hard = MarginalLocality(bins)
soft = MarginalLocality(bins, smoothness=0.3)

reference = np.array([1.0])
for value in (1.0, 1.9, 2.1, 5.0):
    point = np.array([value])
    print(value, hard.locality(reference, point), soft.locality(reference, point))
