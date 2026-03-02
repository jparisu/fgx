"""Average prediction curve/scatter over individual sample predictions."""

from __future__ import annotations

import numpy as np

from fgx.explaining.visualing.basing.PredictionFeatureVisualizationTechnique import (
    PredictionFeatureVisualizationTechnique,
)
from fgx.visualizing.dataplotting.d2.primitiving import Line_DP2, Scatter_DP2


class AveragingPredictionsVisualization(PredictionFeatureVisualizationTechnique):
    """Build weighted average of individual prediction curves."""

    def build(self) -> Line_DP2 | Scatter_DP2:
        y_values = self.output_average_target()

        if self.is_numeric_feature():
            x_values = np.asarray(self.grid_feature_values(), dtype=float)
            params = self.merge_params(
                {
                    "color": "blue",
                    "linewidth": 2.0,
                    "label": "average prediction",
                },
                self._params,
            )
            return Line_DP2(x=x_values, y=y_values, params=params)

        x_values = self.grid_feature_values()
        params = self.merge_params(
            {
                "color": "blue",
                "markersize": 7.0,
                "label": "average prediction",
            },
            self._params,
        )
        return Scatter_DP2(x=x_values, y=y_values, params=params)
