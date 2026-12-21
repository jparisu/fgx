"""A kernel for categories: the same category weighs most; the others share a small weight."""

import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, CategoricalKernel, GaussianKernel

# One categorical dimension with 3 categories (codes 0, 1, 2), smoothed with lambda 0.2.
kernel = CategoricalKernel(GaussianKernel(Bandwidth.from_widths(np.array([1.0]))), [3], [0.2])
codes = np.array([[0.0], [1.0], [2.0]])
print(kernel.localities(np.array([0.0]), codes).round(4))
