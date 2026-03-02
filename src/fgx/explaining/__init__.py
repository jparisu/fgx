"""Explanation module split into statistical and visual subpackages."""

from fgx.coring.ExplainerContext import ExplainerContext as ExplanationContext

from . import statizing, visualing

__all__ = ["ExplanationContext", "statizing", "visualing"]
