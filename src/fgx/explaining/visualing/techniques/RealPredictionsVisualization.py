"""Scatter visualization of real feature values and model predictions."""

from __future__ import annotations

from fgx.explaining.visualing.basing.PredictionFeatureVisualizationTechnique import (
    PredictionFeatureVisualizationTechnique,
)
from fgx.visualizing.dataplotting.d2.primitiving import Scatter_DP2


class RealPredictionsVisualization(PredictionFeatureVisualizationTechnique):
    """Build a scatter plot with real dataset values and predictions."""

    def build(self) -> Scatter_DP2:
        x_values = self.real_feature_values()
        y_values = self.output_real_predictions()
        params = self.merge_params(
            {
                "alpha": 0.6,
                "markersize": 5.0,
                "label": "real predictions",
            },
            self._params,
        )
        return Scatter_DP2(x=x_values, y=y_values, params=params)
