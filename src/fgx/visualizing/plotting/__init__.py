"""Derived plotters that turn generic math objects into composite plots."""

from fgx.visualizing.plotting.BandPlot import BandPlot
from fgx.visualizing.plotting.DistributionPlot import DistributionPlot
from fgx.visualizing.plotting.GroupedDistributionPlot import GroupedDistributionPlot
from fgx.visualizing.plotting.LinePlot import LinePlot
from fgx.visualizing.plotting.MultiLinePlot import MultiLinePlot
from fgx.visualizing.plotting.RugPlot import RugPlot
from fgx.visualizing.plotting.ScatterPlot import ScatterPlot
from fgx.visualizing.plotting.WeightedLinePlot import WeightedLinePlot

__all__ = [
    "BandPlot",
    "DistributionPlot",
    "GroupedDistributionPlot",
    "LinePlot",
    "MultiLinePlot",
    "RugPlot",
    "ScatterPlot",
    "WeightedLinePlot",
]
