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
    dimension_names: list[str] | None = None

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

        # Check optional dimension names
        if self.dimension_names is not None:
            if len(self.dimension_names) != len(self.grid):
                if throw:
                    raise ValueError("dimension_names length must match number of dimensions.")
                return False
            if len(set(self.dimension_names)) != len(self.dimension_names):
                if throw:
                    raise ValueError("dimension_names must be unique.")
                return False

        return True

    def shape(self) -> tuple[int, ...]:
        """
        Get the shape of the grid.

        Returns:
            tuple[int, ...]: Shape of the grid.
        """
        return tuple(int(self.grid[i].shape[0]) for i in range(len(self.grid)))

    def __getitem__(self, index: int | str) -> np.ndarray:
        """
        Get the dimension at the specified index.
        Args:
            index (int | str): Index or name of the dimension to retrieve.
        Returns:
            np.ndarray: The dimension at the specified index.
        """
        if isinstance(index, str):
            index = self._dimension_index_from_name(index)
        return self.grid[index]

    def has_dimension_names(self) -> bool:
        """
        Check whether dimension names are set.

        Returns:
            bool: True if names are set, False otherwise.
        """
        return self.dimension_names is not None

    def set_dimension_names(self, names: list[str]) -> None:
        """
        Set names for all grid dimensions.

        Args:
            names (list[str]): Names for each dimension in order.

        Returns:
            None
        """
        if len(names) != len(self.grid):
            raise ValueError("dimension_names length must match number of dimensions.")
        if len(set(names)) != len(names):
            raise ValueError("dimension_names must be unique.")
        self.dimension_names = list(names)

    def get_dimension_names(self) -> list[str]:
        """
        Get all dimension names.

        Returns:
            list[str]: Dimension names.
        """
        if self.dimension_names is None:
            raise ValueError("dimension_names are not set.")
        return list(self.dimension_names)

    def get_dimension_name(self, index: int) -> str:
        """
        Get a dimension name by index.

        Args:
            index (int): Dimension index.

        Returns:
            str: Name of the requested dimension.
        """
        if self.dimension_names is None:
            raise ValueError("dimension_names are not set.")
        return self.dimension_names[index]

    def _dimension_index_from_name(self, name: str) -> int:
        if self.dimension_names is None:
            raise ValueError("dimension_names are not set.")
        try:
            return self.dimension_names.index(name)
        except ValueError as exc:
            raise KeyError(f"Dimension name '{name}' not found.") from exc
