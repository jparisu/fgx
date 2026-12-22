"""The locality of the m-PDP: points in the same bin are close, in every dimension."""

import numpy as np

from fgx.mathing.localiting.marginalizing import MarginalLocality

locality = MarginalLocality([np.array([0.0, 1.0, 2.0]), np.array([0.0, 5.0, 10.0])])
point = np.array([0.5, 2.0])
others = np.array([[0.9, 4.0], [1.5, 4.0], [1.5, 7.0]])  # same bins, one differs, both differ
print(locality.localities(point, others))
print(
    MarginalLocality([np.array([0.0, 1.0, 2.0])], smoothness=0.25).locality(
        point[:1], others[1, :1]
    )
)
