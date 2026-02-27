from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class DataHolder(ABC):
    """
    Abstract base class for holding and managing data.

    So far, it is only used for typing purposes.
    """

    # =========================================================================
    # Checking methods

    def check(self, throw: bool = True) -> bool:
        """
        Abstract method to check if the data is valid.
        Args:
            throw (bool): Whether to throw an exception if the data is invalid.
        Returns:
            bool: True if valid, False otherwise.

        Note:
            It is not required to implement this method, but highly recommended.
        """
        return True

    # =========================================================================
    # Shape and dimension methods

    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """
        Abstract method to get the shape of the data.
        Returns:
            tuple[int, ...]: Shape of the data.
        """
        pass

    def dim(self) -> int:
        """
        Get the number of dimensions of the data.
        Returns:
            int: Number of dimensions of the data.
        """
        return len(self.shape())

    def __len__(self) -> int:
        """
        Get the length of the shape of the data.
        Returns:
            int: Length of the shape of the data.
        """
        return self.dim()

    # =========================================================================
    # Access methods

    @abstractmethod
    def __getitem__(self, key: Any) -> np.ndarray:
        """
        Abstract method to get an item from the data.
        Args:
            index (int): Index of the item to get.
        Returns:
            DataHolder: The requested item.
        """
        pass
