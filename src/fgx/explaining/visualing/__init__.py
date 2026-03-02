"""Visual explanation techniques for one-feature contexts."""

from fgx.explaining.visualing import classifying, regressing
from fgx.explaining.visualing.factory import (
    averaging_predictions,
    distribution,
    histogram,
    individual_predictions,
    real_predictions,
)
from fgx.explaining.visualing.types import ExplanationContext

__all__ = [
    "ExplanationContext",
    "averaging_predictions",
    "classifying",
    "distribution",
    "histogram",
    "individual_predictions",
    "real_predictions",
    "regressing",
]
