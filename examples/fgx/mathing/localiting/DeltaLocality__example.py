"""The delta locality: only equal points are close, up to a tolerance, with a chosen value."""

import numpy as np

from fgx.mathing.localiting import DeltaLocality

exact = DeltaLocality()
print(exact.locality(np.array([1.0, 2.0]), np.array([1.0, 2.0])))
print(exact.locality(np.array([1.0, 2.0]), np.array([1.0, 2.1])))
print(DeltaLocality(tolerance=0.2).locality(np.array([1.0, 2.0]), np.array([1.0, 2.1])))
print(DeltaLocality(value=0.5).locality(np.array([1.0, 2.0]), np.array([1.0, 2.0])))
