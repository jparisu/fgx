"""Explanation module split into statistical and visual subpackages."""

from fgx.coring.ExplanationContext import ExplanationContext

from . import statizing, visualing

__all__ = ["ExplanationContext", "statizing", "visualing"]
