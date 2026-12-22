"""A cyclic kernel measures distances around a period: December is next to January."""

import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, CyclicKernel, GaussianKernel

linear = GaussianKernel(Bandwidth.from_widths(np.array([1.5])))
months = CyclicKernel(linear, [12.0])
january = np.array([1.0])
for month in (2.0, 6.0, 12.0):
    other = np.array([month])
    print(
        month, round(linear.locality(january, other), 4), round(months.locality(january, other), 4)
    )
