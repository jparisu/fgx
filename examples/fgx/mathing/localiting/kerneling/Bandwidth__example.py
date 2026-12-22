"""A bandwidth: the matrix that scales distances before a kernel turns them into weights."""

import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth

widths = Bandwidth.from_widths(np.array([0.5, 2.0]))  # one width per dimension
print(widths.matrix)  # the squared widths on the diagonal
print(widths.widths, widths.determinant)
print(Bandwidth.from_value(4.0).widths)  # a one-dimensional variance of 4: width 2
