"""The Gaussian kernel: weights that fall smoothly with the distance and never reach zero."""

import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel

kernel = GaussianKernel(Bandwidth.from_widths(np.array([1.0])))
distances = np.array([[0.0], [1.0], [2.0], [4.0]])
print(kernel.localities(np.array([0.0]), distances).round(4))
print(round(kernel.max_locality(), 4))
