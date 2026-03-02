"""Histogram visualization for the selected study feature."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.explaining.visualing.basing.BaseFeatureVisualizationTechnique import BaseFeatureVisualizationTechnique
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting.d2.primitiving import Histogram_DP2


class HistogramVisualization(BaseFeatureVisualizationTechnique):
    """Build a histogram plotter for a single study feature."""

    def __init__(
        self,
        context: ExplanationContext,
        feature: str,
        *,
        bins: int | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(context=context, feature=feature, params=params)
        self._bins = bins

    def _resolve_bins(self) -> int:
        if self._bins is not None:
            return int(self._bins)

        marginal_bins = self._context.marginal_bin_count(feature=self._feature)
        if marginal_bins is not None:
            return int(marginal_bins)

        if self.is_categorical_feature():
            return int(max(1, len(np.unique(self.grid_feature_values()))))

        return 30

    def build(self) -> Histogram_DP2:
        values = self.real_feature_values()
        if self.is_numeric_feature():
            hist_values = np.asarray(values, dtype=float)
        else:
            hist_values = self.encode_categories(values)

        params = self.merge_params(
            {
                "bins": self._resolve_bins(),
                "alpha": 0.35,
                "density": False,
                "label": "histogram",
            },
            self._params,
        )
        return Histogram_DP2(values=hist_values, params=params)
