from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class DataHolder(ABC):
    """
    Abstract base class for holding and managing data.

    A ``DataHolder`` exposes shape and indexed-access semantics and acts as a
    common interface for concrete structures such as grids and hyperplanes.
    """

    # =========================================================================
    # Checking methods

    def check(self, throw: bool = True) -> bool:
        """
        Validate holder-specific invariants.

        Args:
            throw (bool): If ``True``, invalid states should raise an exception.
                If ``False``, implementations should return ``False``.

        Returns:
            bool: ``True`` when valid, ``False`` when invalid and ``throw=False``.

        Note:
            Concrete classes are encouraged to override this method.
        """
        return True

    # =========================================================================
    # Shape and dimension methods

    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """
        Return holder shape.

        Returns:
            tuple[int, ...]: Data shape.
        """
        pass

    def dim(self) -> int:
        """
        Return rank of the held data.

        Returns:
            int: Number of dimensions.
        """
        return len(self.shape())

    def __len__(self) -> int:
        """
        Return rank of the held data.

        Returns:
            int: Number of dimensions.
        """
        return self.dim()

    # =========================================================================
    # Access methods

    @abstractmethod
    def __getitem__(self, key: Any) -> np.ndarray:
        """
        Return an indexed view/value from the holder.

        Args:
            key (Any): Indexing key accepted by the concrete implementation.

        Returns:
            np.ndarray: Indexed value or slice.
        """
        pass
