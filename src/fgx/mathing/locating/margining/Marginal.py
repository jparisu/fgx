"""Binary marginal locality weights."""

from __future__ import annotations

# pylint: disable=arguments-differ,invalid-name
import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.locating.Locality import Locality
from fgx.mathing.locating.margining.MarginalLocality import MarginalLocality


class Marginal(Locality):
    """Calculate locality weights from a MarginalLocality partition."""

    def __init__(self, locality: MarginalLocality | None = None) -> None:
        """Store an optional default marginal locality partition.

        Args:
            locality: Default partition used when calls omit one.
        """
        self._locality = locality

    @property
    def locality(self) -> MarginalLocality | None:
        """Return the default marginal locality partition.

        Returns:
            The stored default partition, if any.
        """
        return self._locality

    def apply(
        self,
        left: float | ArrayLike,
        right: float | ArrayLike | None = None,
        locality: MarginalLocality | None = None,
    ) -> float | NDArray[np.float64]:
        """Return the marginal locality weight between left and right.

        Args:
            left: Left-hand point or batch of points.
            right: Right-hand point or batch of points. When omitted, zeros are used.
            locality: Optional call-time partition override.

        Returns:
            Binary locality weights for each point pair.

        Raises:
            ValueError: If no marginal locality partition is available.
        """
        resolved_locality = locality if locality is not None else self._locality
        if resolved_locality is None:
            raise ValueError("A MarginalLocality must be provided either at construction or call time.")

        shared = np.asarray(resolved_locality.shares_bin(left=left, right=right), dtype=float)
        return float(shared) if shared.ndim == 0 else shared
