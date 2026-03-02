"""Individual prediction curves for each real dataset sample."""

from __future__ import annotations

import numpy as np

from fgx.explaining.visualing.basing.PredictionFeatureVisualizationTechnique import (
    PredictionFeatureVisualizationTechnique,
)
from fgx.visualizing.dataplotting.d2.derivating import WeightedOpacityLine_DP2
from fgx.visualizing.dataplotting.d2.primitiving import Line_DP2
from fgx.visualizing.dataplotting.primitiving import DP_Collection


class IndividualPredictionsVisualization(PredictionFeatureVisualizationTechnique):
    """Build multiple prediction lines, one per real dataset sample."""

    def build(self) -> DP_Collection:
        stacked_predictions = self.output_stacked_predictions()
        stacked_weights = self.output_locality_weights()

        base_params = self.merge_params(
            {
                "color": "gray",
                "linewidth": 1.0,
                "alpha": 0.7,
                "label": "individual predictions",
            },
            self._params,
        )

        collection = DP_Collection(single_label=True)
        if self.is_numeric_feature():
            x_values = np.asarray(self.grid_feature_values(), dtype=float)
            for sample_idx in range(stacked_predictions.n_planes()):
                y_values = np.asarray(stacked_predictions.targets[sample_idx], dtype=float).reshape(-1)
                weights = np.asarray(stacked_weights.targets[sample_idx], dtype=float).reshape(-1)
                collection.add(WeightedOpacityLine_DP2(x=x_values, y=y_values, weights=weights, params=base_params))
            return collection

        x_values = self.grid_feature_values()
        for sample_idx in range(stacked_predictions.n_planes()):
            y_values = np.asarray(stacked_predictions.targets[sample_idx], dtype=float).reshape(-1)
            weights = np.asarray(stacked_weights.targets[sample_idx], dtype=float).reshape(-1)

            sample_alpha = float(np.clip(np.mean(weights), 0.0, 1.0))
            sample_params = dict(base_params)
            base_alpha = sample_params.get("alpha")
            if base_alpha is None:
                sample_params["alpha"] = sample_alpha
            else:
                sample_params["alpha"] = float(np.clip(float(base_alpha) * sample_alpha, 0.0, 1.0))

            collection.add(Line_DP2(x=x_values, y=y_values, params=sample_params))

        return collection
