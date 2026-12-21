"""The triangular kernel: weights that fall in a straight line to zero at the width."""

import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, TriangularKernel

kernel = TriangularKernel(Bandwidth.from_widths(np.array([1.0])))
distances = np.array([[0.0], [0.5], [1.0], [2.0]])
print(kernel.localities(np.array([0.0]), distances).round(4))
