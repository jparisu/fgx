"""The Gaussian kernel scaled to integrate to 1 in any dimension, as a density must."""

import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel, NormalizedGaussianKernel

width = Bandwidth.from_widths(np.array([1.0, 1.0]))
origin = np.array([0.0, 0.0])
print(round(GaussianKernel(width).locality(origin, origin), 4))  # not a 2-D density
print(round(NormalizedGaussianKernel(width).locality(origin, origin), 4))  # 1 / (2 pi)
