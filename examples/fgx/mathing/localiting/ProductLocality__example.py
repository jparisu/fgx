"""Multiply localities that each compare one block of the point."""

import numpy as np

from fgx.mathing.localiting import ProductLocality, UniformLocality
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel

gaussian = NormalizedGaussianKernel(Bandwidth.from_widths(np.array([1.0])))
product = ProductLocality([gaussian, UniformLocality(0.5)], dimensions=[1, 2])

point = np.array([0.0, 0.0, 0.0])
others = np.array([[0.0, 9.0, 9.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
print(product.dimension, product.localities(point, others).round(4))
