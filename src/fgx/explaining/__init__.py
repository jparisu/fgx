"""Explanation figures: explanations drawn as panels and as grids of panels.

- :mod:`~fgx.explaining.summarizing` turns an explanation into numbers: the
  mean, the ICE curves, the spread and the reliability;
- :mod:`~fgx.explaining.layering` turns those numbers into the pieces of a
  panel (the layers), and names the standard ones (``"PDP"``, ``"l-ICE"``, ...);
- :mod:`~fgx.explaining.canvasing` draws the layers of one feature on one
  figure (:class:`Canvas`);
- :mod:`~fgx.explaining.gridding` draws the standard figure, a grid of
  canvases that share their axes (:class:`ExplanationGridPlot`).
"""

from fgx.explaining.canvasing import Canvas
from fgx.explaining.gridding import ExplanationGridPlot
from fgx.explaining.layering import (
    BandLayer,
    ClassDensityLayer,
    ClassDistributionLayer,
    ClassStackLayer,
    DistributionLayer,
    IceLayer,
    Layer,
    LayerRegistry,
    MeanLayer,
    PointsLayer,
    build_default_registry,
)
from fgx.explaining.summarizing import ExplanationSummary, ExplanationSummary1D

__all__ = [
    "BandLayer",
    "Canvas",
    "ClassDensityLayer",
    "ClassDistributionLayer",
    "ClassStackLayer",
    "DistributionLayer",
    "ExplanationGridPlot",
    "ExplanationSummary",
    "ExplanationSummary1D",
    "IceLayer",
    "Layer",
    "LayerRegistry",
    "MeanLayer",
    "PointsLayer",
    "build_default_registry",
]
