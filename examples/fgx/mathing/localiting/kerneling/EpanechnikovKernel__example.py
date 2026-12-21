"""The Epanechnikov kernel: a parabola that reaches zero at its width."""

import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, EpanechnikovKernel

kernel = EpanechnikovKernel(Bandwidth.from_widths(np.array([1.0])))
distances = np.array([[0.0], [0.5], [1.0], [2.0]])
print(kernel.localities(np.array([0.0]), distances).round(4))  # zero from the width on
