"""Core explanation orchestration for :mod:`fgx`.

The :mod:`fgx.coring` package exposes the high-level classes that turn model
configuration into explanation-ready objects:

- :class:`ConfigurationContext` builds the virtual dataset and prediction grid.
- :class:`PredictionContext` caches grid-aligned model outputs.
- :class:`LocalityContext` manages built-in and custom locality functions.
- :class:`FGXplanation` bundles predictions and locality weights.
- :class:`ExplanationContext` coordinates the full generation workflow.
"""

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.LocalityContext import LocalityContext
from fgx.coring.PredictionContext import PredictionContext

__all__ = [
    "ExplanationContext",
    "FGXplanation",
    "LocalityContext",
    "PredictionContext",
    "ConfigurationContext",
]
