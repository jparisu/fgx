from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fgx.mathing.dataholding.DataHolder import DataHolder
from fgx.mathing.dataholding.Grid import Grid


@dataclass
class HyperPlane(DataHolder):
    """
    A data class representing a N dimensional grid and N target dimensions with a value for each point in the grid.
    Every HyperPlane inside targets has the same grid.

    Attributes:
        base (Grid): The base grid defining the HyperPlane.
        target (np.ndarray): The target values associated with each point in the HyperPlane.
    """

    base: Grid
    target: np.ndarray

    def check(self, throw: bool = True) -> bool:
        """
        Check if the provided base and weights are valid for a HyperPlane.
        Returns:
            bool: True if valid, False otherwise.
        """
        # Check base validity
        if not self.base.check(throw):
            return False

        # Check target has a shape compatible with base
        expected_shape = (s for s in self.base.shape())
        if self.target.shape != tuple(expected_shape):
            if throw:
                raise ValueError("Target shape is not compatible with base shape.")
            return False

        return True

    def shape(self) -> tuple[int, ...]:
        """
        Get the shape of the HyperPlane.
        Returns:
            tuple[int, ...]: Shape of the HyperPlane.
        """
        return self.target.shape

    def __getitem__(self, index: int) -> np.ndarray:
        """
        Get the base, target, and weights at the specified index.
        Args:
            index (int): Index of the point to retrieve.
        """
        return self.target[index]

    def max(self) -> float:
        """
        Get the maximum target in the HyperPlane.
        Returns:
            float: Maximum weight.
        """
        return np.max(self.target)

    def min(self) -> float:
        """
        Get the minimum target in the HyperPlane.
        Returns:
            float: Minimum weight.
        """
        return np.min(self.target)
