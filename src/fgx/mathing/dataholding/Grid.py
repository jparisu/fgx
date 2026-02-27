from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fgx.mathing.dataholding.DataHolder import DataHolder


@dataclass
class Grid(DataHolder):
    """
    A data class representing N arrays to form a N dimensional grid.

    Attributes:
        grid (list[np.ndarray]): List of N arrays representing the grid dimensions.
    """

    grid: list[np.ndarray]

    def check(self, throw: bool = True) -> bool:
        """
        Check if the provided base dimensions are valid for a Grid.
        Returns:
            bool: True if valid, False otherwise.
        """
        # Check base is N dimensional
        if len(self.grid) < 1:
            if throw:
                raise ValueError("Base must be at least 1 dimensional.")
            return False

        # Check every dimension is a 1D array
        for dimension in self.grid:
            if dimension.ndim != 1:
                if throw:
                    raise ValueError("Every dimension in the grid must be a 1D array.")
                return False

        return True

    def shape(self) -> tuple[int, ...]:
        """
        Get the shape of the grid.

        Returns:
            tuple[int, ...]: Shape of the grid.
        """
        return tuple(int(self.grid[i].shape[0]) for i in range(len(self.grid)))

    def __getitem__(self, index: int) -> np.ndarray:
        """
        Get the dimension at the specified index.
        Args:
            index (int): Index of the dimension to retrieve.
        Returns:
            np.ndarray: The dimension at the specified index.
        """
        return self.grid[index]
