"""Visual explanation functions bridging ``ExplanationContext`` to ``DataPlotter``."""

from fgx.explaining.visualing import classifying, regressing
from fgx.explaining.visualing.factory import (
    averaging_explanation,
    averaging_predictions,
    distribution,
    feature_values,
    histogram,
    individual_predictions,
    locality_accumulation,
    prediction_distributions,
    prediction_distributions_3d,
    prediction_sigma_bands,
    real_predictions,
    real_predictions_overlap,
    real_predictions_stacked,
)
from fgx.explaining.visualing.types import ExplanationContext

__all__ = [
    "ExplanationContext",
    "averaging_explanation",
    "averaging_predictions",
    "classifying",
    "distribution",
    "feature_values",
    "histogram",
    "individual_predictions",
    "locality_accumulation",
    "prediction_distributions",
    "prediction_distributions_3d",
    "prediction_sigma_bands",
    "real_predictions",
    "real_predictions_overlap",
    "real_predictions_stacked",
    "regressing",
]
