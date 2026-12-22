"""The uniform kernel: the same weight up to the width, zero beyond it."""

import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, UniformKernel

kernel = UniformKernel(Bandwidth.from_widths(np.array([1.0])))
distances = np.array([[0.0], [0.5], [0.99], [1.5]])
print(kernel.localities(np.array([0.0]), distances).round(4))
