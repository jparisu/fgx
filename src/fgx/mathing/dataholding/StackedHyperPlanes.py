from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fgx.mathing.dataholding.DataHolder import DataHolder
from fgx.mathing.dataholding.Grid import Grid
from fgx.mathing.dataholding.HyperPlane import HyperPlane


@dataclass
class StackedHyperPlanes(DataHolder):
    """
    Container of multiple hyperplanes sharing the same base grid.

    Names for planes are optional. If names are set, planes can be addressed by
    either index or name.
    """

    base: Grid
    targets: list[np.ndarray]
    plane_names: list[str] | None = None

    def check(self, throw: bool = True) -> bool:
        """Validate base grid, targets, and optional names."""
        if not self.base.check(throw=throw):
            return False

        if len(self.targets) == 0:
            if throw:
                raise ValueError("At least one target hyperplane is required.")
            return False

        expected_shape = self.base.shape()
        for target in self.targets:
            if np.asarray(target).shape != expected_shape:
                if throw:
                    raise ValueError("Every target shape must match base shape.")
                return False

        if self.plane_names is not None:
            if len(self.plane_names) != len(self.targets):
                if throw:
                    raise ValueError("plane_names length must match number of targets.")
                return False
            if len(set(self.plane_names)) != len(self.plane_names):
                if throw:
                    raise ValueError("plane_names must be unique.")
                return False

        return True

    def shape(self) -> tuple[int, ...]:
        """Return stacked shape as ``(n_planes, *base_shape)``."""
        return (len(self.targets), *self.base.shape())

    def __getitem__(self, key: int | str) -> np.ndarray:
        """Get target array by index or name."""
        if isinstance(key, str):
            key = self._plane_index_from_name(key)
        return self.targets[key]

    def n_planes(self) -> int:
        """Return number of hyperplanes."""
        return len(self.targets)

    def has_plane_names(self) -> bool:
        """Return whether plane names are set."""
        return self.plane_names is not None

    def set_plane_names(self, names: list[str]) -> None:
        """Set names for all stacked hyperplanes."""
        if len(names) != len(self.targets):
            raise ValueError("plane_names length must match number of targets.")
        if len(set(names)) != len(names):
            raise ValueError("plane_names must be unique.")
        self.plane_names = list(names)

    def get_plane_names(self) -> list[str]:
        """Return all plane names."""
        if self.plane_names is None:
            raise ValueError("plane_names are not set.")
        return list(self.plane_names)

    def get_plane_name(self, index: int) -> str:
        """Return a plane name by index."""
        if self.plane_names is None:
            raise ValueError("plane_names are not set.")
        return self.plane_names[index]

    def get_hyperplane(self, key: int | str) -> HyperPlane:
        """Return a ``HyperPlane`` view by index or name."""
        return HyperPlane(base=self.base, target=np.asarray(self[key]))

    def _plane_index_from_name(self, name: str) -> int:
        if self.plane_names is None:
            raise ValueError("plane_names are not set.")
        try:
            return self.plane_names.index(name)
        except ValueError as exc:
            raise KeyError(f"Plane name '{name}' not found.") from exc
