"""Backend-agnostic data-plotting elements for matplotlib and plotly."""

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.boxing import (
    BoxPlot,
    BoxPlotParameter,
    ViolinPlot,
    ViolinPlotParameter,
)
from fgx.visualizing.elementing.grouping import Collection, Empty, GroupedDistribution
from fgx.visualizing.elementing.histograming import (
    Histogram,
    HistogramParameter,
    StackedHistogram,
    StackedHistogramParameter,
)
from fgx.visualizing.elementing.lining import (
    Line,
    LineBundle,
    LineCloud,
    LineParameter,
    SegmentedLine,
    WeightedOpacityLine,
    WeightedOpacityLineParameter,
    WeightedWidthLine,
    WeightedWidthLineParameter,
)
from fgx.visualizing.elementing.paneling import MatplotlibPanel, Panel, PlotlyPanel
from fgx.visualizing.elementing.pointing import (
    ErrorBar,
    ErrorBarParameter,
    Point,
    PointParameter,
    Rug,
    Scatter,
    ScatterParameter,
)
from fgx.visualizing.elementing.spanning import (
    Area,
    AreaBetweenCurve,
    AreaParameter,
    AreaUnderCurve,
    StackedArea,
    StackedAreaParameter,
)

__all__ = [
    # basing
    "DataPlotter",
    "DataPlotterParameter",
    # paneling
    "Panel",
    "MatplotlibPanel",
    "PlotlyPanel",
    # pointing
    "Point",
    "PointParameter",
    "Scatter",
    "ScatterParameter",
    "Rug",
    "ErrorBar",
    "ErrorBarParameter",
    # lining
    "Line",
    "LineBundle",
    "LineCloud",
    "SegmentedLine",
    "LineParameter",
    "WeightedWidthLine",
    "WeightedWidthLineParameter",
    "WeightedOpacityLine",
    "WeightedOpacityLineParameter",
    # spanning
    "Area",
    "AreaBetweenCurve",
    "AreaParameter",
    "AreaUnderCurve",
    "StackedArea",
    "StackedAreaParameter",
    # histograming
    "Histogram",
    "HistogramParameter",
    "StackedHistogram",
    "StackedHistogramParameter",
    # boxing
    "BoxPlot",
    "BoxPlotParameter",
    "ViolinPlot",
    "ViolinPlotParameter",
    # grouping
    "Collection",
    "Empty",
    "GroupedDistribution",
]
