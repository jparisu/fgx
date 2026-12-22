"""Layers: the pieces of an explanation panel, and the registry of their standard names.

A layer reads an explanation context and draws one piece of a panel: the ICE
curves, the mean, the spread band, the data points, the class probabilities
or the feature distribution. :data:`LayerRegistry` maps the standard names
(``"PDP"``, ``"l-ICE"``, ``"l-PDP-std"``, ...) to ready-made layers.
"""

from fgx.explaining.layering.BandLayer import BandLayer
from fgx.explaining.layering.ClassDensityLayer import ClassDensityLayer
from fgx.explaining.layering.ClassDistributionLayer import ClassDistributionLayer
from fgx.explaining.layering.ClassStackLayer import ClassStackLayer
from fgx.explaining.layering.DistributionLayer import DistributionLayer
from fgx.explaining.layering.IceLayer import IceLayer
from fgx.explaining.layering.Layer import Layer
from fgx.explaining.layering.LayerRegistry import LayerRegistry, build_default_registry
from fgx.explaining.layering.MeanLayer import MeanLayer
from fgx.explaining.layering.PointsLayer import PointsLayer

__all__ = [
    "BandLayer",
    "ClassDensityLayer",
    "ClassDistributionLayer",
    "ClassStackLayer",
    "DistributionLayer",
    "IceLayer",
    "Layer",
    "LayerRegistry",
    "MeanLayer",
    "PointsLayer",
    "build_default_registry",
]
