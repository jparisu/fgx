"""Bin limits: the equal-width bins of each dimension, set by hand or from data."""

import numpy as np

from fgx.mathing.localiting.marginalizing import BinLimits
from fgx.mathing.randoming import RandomGenerator

print(BinLimits([np.array([0.0, 1.0, 2.0, 3.0])]).limits)  # equal-width bins
data = RandomGenerator(0).normal(5.0, 2.0, 200).reshape(-1, 1)
print(BinLimits.from_bins(data, 4).limits[0].round(2))  # four equal bins over the data
print(len(BinLimits.from_silverman_bins(data).limits[0]) - 1)  # as many bins as Silverman fits
