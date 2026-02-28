"""Unified explainability result container for FGX."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fgx.mathing.dataholding.Grid import Grid
from fgx.mathing.dataholding.HyperPlane import HyperPlane
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes
from fgx.utilizing.decorating.cache import cache_method


@dataclass
class FGXplanation:
    """Container for explainability outputs and optional locality weights.

    Args:
        outputs: Mapping from output name to stacked hyperplanes.
        grade: Derivative grade represented by the outputs.
        locality_weights: Optional locality weight planes shared by every output.
        locality_technique: Optional locality name used to build ``locality_weights``.
    """

    outputs: dict[str, StackedHyperPlanes]
    grade: int = 0
    locality_weights: StackedHyperPlanes | None = None
    locality_technique: str | None = None

    def __post_init__(self) -> None:
        """Validate output and locality-weight shape compatibility.

        Returns:
            None

        Raises:
            ValueError: If outputs are empty or grid/sample dimensions are incompatible.
        """
        if not self.outputs:
            raise ValueError("FGXplanation requires at least one output.")

        first = next(iter(self.outputs.values()))
        base_shape = first.base.shape()
        n_samples = first.n_planes()

        for stacked in self.outputs.values():
            if stacked.base.shape() != base_shape:
                raise ValueError("All outputs must share the same grid shape.")
            if stacked.n_planes() != n_samples:
                raise ValueError("All outputs must share the same sample count.")

        if self.locality_weights is not None:
            if self.locality_weights.base.shape() != base_shape:
                raise ValueError("locality_weights grid shape must match output grid shape.")
            if self.locality_weights.n_planes() != n_samples:
                raise ValueError("locality_weights sample count must match output sample count.")

    @classmethod
    def from_stacked(
        cls,
        stacked_outputs: list[StackedHyperPlanes],
        output_names: list[str] | None = None,
        *,
        grade: int = 0,
        locality_weights: StackedHyperPlanes | None = None,
        locality_technique: str | None = None,
    ) -> FGXplanation:
        """Build ``FGXplanation`` from ordered stacked outputs.

        Args:
            stacked_outputs: Ordered stacked outputs.
            output_names: Optional names aligned with ``stacked_outputs``.
            grade: Derivative grade represented by outputs.
            locality_weights: Optional locality weight planes.
            locality_technique: Optional locality name used to build weights.

        Returns:
            FGXplanation: New explanation result object.

        Raises:
            ValueError: If ``output_names`` length mismatches output count.
        """
        if output_names is None:
            if len(stacked_outputs) == 1:
                output_names = ["prediction"]
            else:
                output_names = [f"output_{idx}" for idx in range(len(stacked_outputs))]

        if len(output_names) != len(stacked_outputs):
            raise ValueError(
                "output_names length must match stacked output count. "
                f"Got {len(output_names)} names for {len(stacked_outputs)} outputs."
            )

        outputs = {str(output_names[idx]): stacked for idx, stacked in enumerate(stacked_outputs)}
        return cls(
            outputs=outputs,
            grade=grade,
            locality_weights=locality_weights,
            locality_technique=locality_technique,
        )

    def output_names(self) -> list[str]:
        """Return output names.

        Returns:
            list[str]: Output names in insertion order.
        """
        return list(self.outputs.keys())

    def n_outputs(self) -> int:
        """Return number of outputs.

        Returns:
            int: Number of outputs.
        """
        return len(self.outputs)

    def grid(self) -> Grid:
        """Return shared base grid.

        Returns:
            Grid: Shared base grid.
        """
        return next(iter(self.outputs.values())).base

    def grid_dimension_names(self) -> list[str] | None:
        """Return optional grid dimension names.

        Returns:
            list[str] | None: Dimension names or ``None``.
        """
        grid = self.grid()
        if grid.has_dimension_names():
            return grid.get_dimension_names()
        return None

    def n_samples(self) -> int:
        """Return sample count per output.

        Returns:
            int: Number of sample planes.
        """
        return next(iter(self.outputs.values())).n_planes()

    def sample_names(self) -> list[str] | None:
        """Return optional sample names.

        Returns:
            list[str] | None: Sample names or ``None``.
        """
        stacked = next(iter(self.outputs.values()))
        if stacked.has_plane_names():
            return stacked.get_plane_names()
        return None

    def has_locality(self) -> bool:
        """Return whether locality weights are attached.

        Returns:
            bool: ``True`` if locality weights are present.
        """
        return self.locality_weights is not None

    def get_locality_weights(self) -> StackedHyperPlanes | None:
        """Return locality weights.

        Returns:
            StackedHyperPlanes | None: Locality weights or ``None``.
        """
        return self.locality_weights

    def get_output(self, output: str | int | None = None) -> StackedHyperPlanes:
        """Return stacked output by name/index.

        Args:
            output: Output selector. If ``None`` requires exactly one output.

        Returns:
            StackedHyperPlanes: Selected stacked output.
        """
        output_name = self._resolve_output_name(output)
        return self.outputs[output_name]

    def sample_hyperplane(self, sample: int | str, output: str | int | None = None) -> HyperPlane:
        """Return one sample hyperplane for an output.

        Args:
            sample: Sample index or sample name.
            output: Output selector. If ``None`` requires exactly one output.

        Returns:
            HyperPlane: Selected sample hyperplane.
        """
        stacked = self.get_output(output)
        return stacked.get_hyperplane(sample)

    def sample_target(self, sample: int | str, output: str | int | None = None) -> np.ndarray:
        """Return one sample target array for an output.

        Args:
            sample: Sample index or sample name.
            output: Output selector. If ``None`` requires exactly one output.

        Returns:
            np.ndarray: Selected sample target values.
        """
        return np.asarray(self.sample_hyperplane(sample=sample, output=output).target)

    def datapoint(self, sample: int | str) -> dict[str, HyperPlane]:
        """Return sample hyperplanes for all outputs.

        Args:
            sample: Sample index or sample name.

        Returns:
            dict[str, HyperPlane]: Mapping from output name to sample hyperplane.
        """
        return {name: stacked.get_hyperplane(sample) for name, stacked in self.outputs.items()}

    def datapoint_targets(self, sample: int | str) -> dict[str, np.ndarray]:
        """Return sample target arrays for all outputs.

        Args:
            sample: Sample index or sample name.

        Returns:
            dict[str, np.ndarray]: Mapping from output name to sample target values.
        """
        return {name: np.asarray(stacked[sample]) for name, stacked in self.outputs.items()}

    @cache_method
    def average(self, output: str | int | None = None) -> HyperPlane:
        """Return averaged hyperplane for one output.

        Args:
            output: Output selector. If ``None`` requires exactly one output.

        Returns:
            HyperPlane: Averaged output hyperplane.
        """
        values = self.get_output(output)
        if self.locality_weights is None:
            target = np.mean(np.stack(values.targets, axis=0), axis=0)
            return HyperPlane(base=values.base, target=np.asarray(target, dtype=float))

        return self._weighted_average(values=values, weights=self.locality_weights)

    @cache_method
    def average_target(self, output: str | int | None = None) -> np.ndarray:
        """Return averaged target array for one output.

        Args:
            output: Output selector. If ``None`` requires exactly one output.

        Returns:
            np.ndarray: Averaged target values.
        """
        return np.asarray(self.average(output=output).target)

    @cache_method
    def averages(self) -> dict[str, HyperPlane]:
        """Return averaged hyperplanes for all outputs.

        Returns:
            dict[str, HyperPlane]: Mapping from output name to averaged hyperplane.
        """
        return {name: self.average(output=name) for name in self.output_names()}

    @staticmethod
    def _weighted_average(values: StackedHyperPlanes, weights: StackedHyperPlanes) -> HyperPlane:
        """Aggregate sample-level hyperplanes using sample-level weights.

        Args:
            values: Sample-stacked value planes.
            weights: Sample-stacked weight planes.

        Returns:
            HyperPlane: Weighted average hyperplane.

        Raises:
            ValueError: If shapes or number of sample planes mismatch.
        """
        if values.base is not weights.base and values.base.shape() != weights.base.shape():
            raise ValueError("values and weights must share the same base grid shape.")

        if values.n_planes() != weights.n_planes():
            raise ValueError(
                "values and weights must contain the same number of sample planes. "
                f"Got {values.n_planes()} and {weights.n_planes()}."
            )

        weighted_sum = np.zeros(values.base.shape(), dtype=float)
        total_weight = np.zeros(values.base.shape(), dtype=float)

        for idx in range(values.n_planes()):
            value = np.asarray(values.targets[idx], dtype=float)
            weight = np.asarray(weights.targets[idx], dtype=float)
            weighted_sum = weighted_sum + value * weight
            total_weight = total_weight + weight

        averaged = np.divide(
            weighted_sum,
            total_weight,
            out=np.zeros_like(weighted_sum, dtype=float),
            where=total_weight > 0,
        )

        return HyperPlane(base=values.base, target=averaged)

    def _resolve_output_name(self, output: str | int | None) -> str:
        """Resolve output selector to a concrete output name.

        Args:
            output: Output selector as name, index, or ``None``.

        Returns:
            str: Resolved output name.

        Raises:
            ValueError: If ``output`` is ``None`` while multiple outputs exist.
        """
        if output is None:
            if self.n_outputs() != 1:
                raise ValueError("output must be provided when multiple outputs exist.")
            return self.output_names()[0]

        if isinstance(output, int):
            return self.output_names()[output]

        return output
