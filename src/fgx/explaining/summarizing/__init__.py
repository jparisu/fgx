"""Locality-weighted statistics of explanations, over any number of studied features.

:class:`ExplanationSummary` aggregates an explanation over its dataset axis and
returns hyperplanes; :class:`ExplanationSummary1D` is its one-feature view,
returning the curves, bands and ICE bundles a figure draws.
"""

from fgx.explaining.summarizing._shared import Band, Curve, FeatureKind, ICEBundle
from fgx.explaining.summarizing.ExplanationSummary import ExplanationSummary
from fgx.explaining.summarizing.ExplanationSummary1D import ExplanationSummary1D

__all__ = [
    "Band",
    "Curve",
    "ExplanationSummary",
    "ExplanationSummary1D",
    "FeatureKind",
    "ICEBundle",
]
