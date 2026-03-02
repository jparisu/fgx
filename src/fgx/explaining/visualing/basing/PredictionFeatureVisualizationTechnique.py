"""Prediction-oriented base class for single-feature visualization techniques."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.coring.FGXplanation import FGXplanation
from fgx.explaining.visualing.basing.BaseFeatureVisualizationTechnique import BaseFeatureVisualizationTechnique
from fgx.explaining.visualing.types import ExplanationContext
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes


class PredictionFeatureVisualizationTechnique(BaseFeatureVisualizationTechnique):
    """Base helper for techniques that require model predictions."""

    def __init__(
        self,
        context: ExplanationContext,
        feature: str,
        *,
        output: str | int | None = None,
        locality_technique: str = "uniform",
        params: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            context=context,
            feature=feature,
            locality_technique=locality_technique,
            params=params,
        )
        self._output = output

    def _prediction_explanation(self) -> FGXplanation:
        return self._context.predictions(locality_technique=self._locality_technique, grade=0)

    def _resolve_output(self) -> tuple[int, str]:
        output_names = self._context.output_names()

        if self._output is None:
            return 0, output_names[0]

        if isinstance(self._output, int):
            if self._output < 0 or self._output >= len(output_names):
                raise IndexError(f"Output index {self._output} is out of bounds for {len(output_names)} outputs.")
            return self._output, output_names[self._output]

        output_name = str(self._output)
        if output_name not in output_names:
            raise KeyError(f"Output '{output_name}' not found. Known outputs: {output_names}.")
        return output_names.index(output_name), output_name

    def output_stacked_predictions(self) -> StackedHyperPlanes:
        """Return sample-stacked predictions for the selected output."""
        _, output_name = self._resolve_output()
        return self._prediction_explanation().get_output(output=output_name)

    def output_real_predictions(self) -> np.ndarray:
        """Return selected-output predictions for real dataset rows."""
        output_index, _ = self._resolve_output()
        predictions = self._context.get_configuration().base.get_real_predictions()
        return np.asarray(predictions[output_index], dtype=float)

    def output_average_target(self) -> np.ndarray:
        """Return locality-weighted average target for selected output."""
        _, output_name = self._resolve_output()
        return np.asarray(self._prediction_explanation().average_target(output=output_name), dtype=float)

    def output_locality_weights(self) -> StackedHyperPlanes:
        """Return locality weights aligned with the prediction explanation."""
        prediction = self._prediction_explanation()
        weights = prediction.get_locality_weights()
        if weights is None:
            return self._context.locality_weights(self._locality_technique)
        return weights
