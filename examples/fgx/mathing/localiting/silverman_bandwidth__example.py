"""Silverman's rule of thumb: a kernel width per column, from the spread and the number of rows."""

import numpy as np

from fgx.mathing.localiting import silverman_bandwidth
from fgx.mathing.randoming import RandomGenerator

rng = RandomGenerator(0)
data = np.column_stack([rng.normal(0.0, 1.0, 400), rng.normal(0.0, 5.0, 400)])
print(silverman_bandwidth(data).round(3))  # wider for the column with more spread
print(silverman_bandwidth(data[:50]).round(3))  # fewer rows: wider kernels
print(silverman_bandwidth(data, dimensions=1).round(3))  # each column smoothed alone
