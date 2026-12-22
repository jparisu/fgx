"""Core explanation orchestration for :mod:`fgx`.

The :mod:`fgx.coring` package exposes the high-level classes that turn a model
and its data into explanations:

- :class:`ExplanationConfiguration` holds the model and data, the studied
  features and the localities, and builds the virtual dataset and its grid.
- :class:`ExplanationContext` computes the predictions and the locality weights
  of a configuration and generates explanations.
- :class:`FGXplanation` bundles predictions and locality weights.
"""

from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.coring.FGXplanation import FGXplanation

__all__ = ["ExplanationConfiguration", "ExplanationContext", "FGXplanation"]
