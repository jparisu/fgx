"""The uniform locality: every pair of points is equally close. It is the locality of the PDP."""

import numpy as np

from fgx.mathing.localiting import UniformLocality

uniform = UniformLocality()
print(uniform.locality(np.array([0.0]), np.array([100.0])))
print(uniform.localities(np.array([0.0]), np.array([[1.0], [2.0], [3.0]])))
print(UniformLocality(0.5).value)
