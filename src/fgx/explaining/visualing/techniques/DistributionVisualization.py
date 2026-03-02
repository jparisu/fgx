"""Scatter visualization of feature-value distribution over y=0."""

from __future__ import annotations

import numpy as np

from fgx.explaining.visualing.basing.BaseFeatureVisualizationTechnique import BaseFeatureVisualizationTechnique
from fgx.visualizing.dataplotting.d2.primitiving import Scatter_DP2


class DistributionVisualization(BaseFeatureVisualizationTechnique):
    """Build a y=0 scatter plot to visualize feature-value distribution."""

    def build(self) -> Scatter_DP2:
        x_values = self.real_feature_values()
        y_values = np.zeros(x_values.shape[0], dtype=float)
        params = self.merge_params(
            {
                "alpha": 0.35,
                "markersize": 4.0,
                "label": "distribution",
            },
            self._params,
        )
        return Scatter_DP2(x=x_values, y=y_values, params=params)
