"""Kernels turn a scaled distance into a weight; a cyclic kernel measures it around a period."""

import numpy as np

from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CyclicKernel,
    EpanechnikovKernel,
    GaussianKernel,
)

width = Bandwidth.from_widths(np.array([2.0]))
gaussian = GaussianKernel(width)
print("gaussian at distance 1:", round(gaussian.locality(np.array([0.0]), np.array([1.0])), 4))
print("gaussian maximum:      ", round(gaussian.max_locality(), 4))
print(
    "epanechnikov beyond its width:",
    EpanechnikovKernel(width).locality(np.array([0.0]), np.array([3.0])),
)

# Months: with a period of 12, December (12) is one month from January (1).
months = CyclicKernel(GaussianKernel(width), [12.0])
january, december = np.array([1.0]), np.array([12.0])
print("January-December, cyclic:", round(months.locality(january, december), 4))
print("January-December, linear:", round(gaussian.locality(january, december), 4))
