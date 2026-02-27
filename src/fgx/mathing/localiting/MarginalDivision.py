"""Utilities for dividing a scalar domain into bins (marginals)."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from fgx.mathing.maths import reckon_silverman_bandwidth
from fgx.utilizing.exceptions import ThisShouldNotHappen


class MarginalDivision:
    """Helper class storing sorted bin limits and membership operations."""

    def __init__(self, bin_limits: np.ndarray) -> None:
        limits = np.asarray(bin_limits, dtype=float)
        if limits.ndim != 1 or limits.size < 2:
            raise ValueError("bin_limits must be a 1D array with at least two values")
        self.bin_limits = np.sort(limits)

    def __len__(self) -> int:
        """Return number of bins."""
        return int(len(self.bin_limits) - 1)

    def n_bins(self) -> int:
        """Return number of bins."""
        return len(self)

    def get_bin_limits(self, x: float) -> tuple[float, float]:
        """Return enclosing bin limits for value ``x``."""
        bin_index = self.get_bin_index(x)
        return self.bin_limits[bin_index], self.bin_limits[bin_index + 1]

    def get_bin_index(self, x: float) -> int:
        """Return enclosing bin index for value ``x``."""
        if x < self.bin_limits[0]:
            return 0
        if x >= self.bin_limits[-1]:
            return self.n_bins() - 1

        idx = int(np.searchsorted(self.bin_limits, x, side="right") - 1)
        if 0 <= idx < self.n_bins():
            return idx
        raise ThisShouldNotHappen("Value is out of bounds of the bin limits.")

    def __getitem__(self, index: int) -> tuple[float, float]:
        """Return limits for a specific bin index."""
        if index < 0 or index >= self.n_bins():
            raise IndexError("Bin index out of range.")
        return self.bin_limits[index], self.bin_limits[index + 1]

    def __iter__(self) -> Iterator[tuple[float, float]]:
        """Iterate over all bin limits as ``(min, max)`` tuples."""
        for i in range(self.n_bins()):
            yield self.bin_limits[i], self.bin_limits[i + 1]

    def are_neighbors(self, x: float, y: float) -> bool:
        """Return whether two values fall into the same bin."""
        return self.get_bin_index(x) == self.get_bin_index(y)

    def __call__(self, x: float, y: float) -> bool:
        """Alias for :meth:`are_neighbors`."""
        return self.are_neighbors(x, y)

    @classmethod
    def from_bins(cls, n_bins: int, min_limit: float, max_limit: float) -> MarginalDivision:
        """Create equally spaced bins between explicit limits."""
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        if max_limit <= min_limit:
            raise ValueError("max_limit must be greater than min_limit")
        bin_edges = np.linspace(min_limit, max_limit, n_bins + 1)
        return cls(bin_edges)

    @classmethod
    def from_data(cls, n_bins: int, data: np.ndarray, padding: float = 0.0) -> MarginalDivision:
        """Create equally spaced bins using observed data bounds."""
        values = np.asarray(data, dtype=float)
        data_min = float(np.min(values))
        data_max = float(np.max(values))
        data_range = data_max - data_min
        return cls.from_bins(
            n_bins=n_bins,
            min_limit=data_min - padding * data_range,
            max_limit=data_max + padding * data_range,
        )

    @classmethod
    def by_proportion(
        cls,
        data: np.ndarray,
        bin_width: float | None = None,
        bin_width_std_proportion: float | None = None,
        use_silverman: bool = True,
        padding: float = 0.0,
        min_limit: float | None = None,
        max_limit: float | None = None,
    ) -> MarginalDivision:
        """Create bins based on explicit width or width derived from data dispersion."""
        values = np.asarray(data, dtype=float)
        std = float(np.std(values))

        local_bin_width = bin_width
        if local_bin_width is None:
            if bin_width_std_proportion is not None:
                local_bin_width = float(bin_width_std_proportion * std)
            elif use_silverman:
                local_bin_width = float(reckon_silverman_bandwidth(len(values), std))
            else:
                raise ValueError("Either bin_width or bin_width_std_proportion must be provided.")

        if local_bin_width <= 0:
            raise ValueError("bin width must be positive")

        lower = float(np.min(values) if min_limit is None else min_limit)
        upper = float(np.max(values) if max_limit is None else max_limit)
        data_range = upper - lower
        if data_range <= 0:
            raise ValueError("max_limit must be greater than min_limit")

        n_bins = max(1, int(math.ceil(data_range / local_bin_width)))

        return cls.from_bins(
            n_bins=n_bins,
            min_limit=lower - padding * data_range,
            max_limit=upper + padding * data_range,
        )
