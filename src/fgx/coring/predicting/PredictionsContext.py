"""Prediction context with grade-aware cached outputs."""

from __future__ import annotations

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.FGXplanation import FGXplanation
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes
from fgx.utilizing.decorating.cache import cache_method


class PredictionsContext:
    """Build and cache prediction hyperplanes for different derivative grades.

    Args:
        configuration: Core configuration used to build prediction grids.
    """

    def __init__(self, configuration: CoreConfiguration) -> None:
        """Initialize the prediction context.

        Args:
            configuration: Core configuration used to build prediction grids.

        Returns:
            None
        """
        self._configuration = configuration

    def get_configuration(self) -> CoreConfiguration:
        """Return backing core configuration.

        Returns:
            CoreConfiguration: Backing configuration.
        """
        return self._configuration

    @cache_method
    def get_predictions(self, grade: int = 0) -> list[StackedHyperPlanes]:
        """Return raw stacked predictions for a derivative grade.

        Args:
            grade: Derivative grade where ``0`` means model predictions.

        Returns:
            list[StackedHyperPlanes]: One stacked output per model output channel.

        Raises:
            ValueError: If ``grade`` is negative.
            NotImplementedError: If derivative grades are requested for categorical dimensions.
        """
        if grade < 0:
            raise ValueError("grade must be >= 0.")

        if grade == 0:
            return self._configuration.get_grid_predictions()

        if self._configuration.has_categorical_features():
            raise NotImplementedError("Derivative grades are only supported for numeric study features.")

        previous = self.get_predictions(grade=grade - 1)
        return [self._derive_stacked(stacked) for stacked in previous]

    @cache_method
    def get_explanation(self, grade: int = 0, output_names: list[str] | None = None) -> FGXplanation:
        """Return predictions wrapped in ``FGXplanation``.

        Args:
            grade: Derivative grade where ``0`` means model predictions.
            output_names: Optional output names aligned with output order.

        Returns:
            FGXplanation: Prediction-only explanation (without locality weights).
        """
        return FGXplanation.from_stacked(
            stacked_outputs=self.get_predictions(grade=grade),
            output_names=output_names,
            grade=grade,
        )

    def _derive_stacked(self, stacked: StackedHyperPlanes) -> StackedHyperPlanes:
        """Compute one derivative grade for a stacked output.

        Args:
            stacked: Stacked predictions for one output channel.

        Returns:
            StackedHyperPlanes: Derived stacked predictions.
        """
        targets = [self._derive_target(target, stacked.base.grid) for target in stacked.targets]
        return StackedHyperPlanes(base=stacked.base, targets=targets, plane_names=stacked.plane_names)

    @staticmethod
    def _derive_target(target: np.ndarray, grid_dimensions: list[np.ndarray]) -> np.ndarray:
        """Compute derivative magnitude over grid dimensions.

        Args:
            target: Target array over grid dimensions.
            grid_dimensions: Ordered grid axis values.

        Returns:
            np.ndarray: Numerical derivative (or gradient norm for multi-dimensional grids).

        Raises:
            NotImplementedError: If grid dimensions are not numeric.
        """
        numeric_target = np.asarray(target, dtype=float)

        gradients: list[np.ndarray] = []
        for axis, axis_values in enumerate(grid_dimensions):
            axis_arr = np.asarray(axis_values)
            if axis_arr.size < 2:
                gradients.append(np.zeros_like(numeric_target, dtype=float))
                continue
            if not np.issubdtype(axis_arr.dtype, np.number):
                raise NotImplementedError("Derivative grades require numeric grid dimensions.")

            gradients.append(np.asarray(np.gradient(numeric_target, axis_arr.astype(float), axis=axis), dtype=float))

        if len(gradients) == 1:
            return gradients[0]

        squared_sum = np.zeros_like(numeric_target, dtype=float)
        for gradient in gradients:
            squared_sum = squared_sum + gradient**2
        return np.sqrt(squared_sum)
