"""Backend-agnostic data-plotting elements for matplotlib and plotly."""

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.boxing import (
    BoxPlot,
    BoxPlotParameter,
    ViolinPlot,
    ViolinPlotParameter,
)
from fgx.visualizing.elementing.canvasing import (
    Canvas,
    MatplotlibCanvas,
    PlotlyCanvas,
)
from fgx.visualizing.elementing.grouping import Collection, Empty
from fgx.visualizing.elementing.histograming import (
    Histogram,
    HistogramParameter,
    StackedHistogram,
    StackedHistogramParameter,
)
from fgx.visualizing.elementing.lining import (
    Line,
    LineBundle,
    LineParameter,
    SegmentedLine,
    WeightedOpacityLine,
    WeightedOpacityLineParameter,
    WeightedWidthLine,
    WeightedWidthLineParameter,
)
from fgx.visualizing.elementing.pointing import (
    ErrorBar,
    ErrorBarParameter,
    Point,
    PointParameter,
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
    # canvasing
    "Canvas",
    "MatplotlibCanvas",
    "PlotlyCanvas",
    # pointing
    "Point",
    "PointParameter",
    "Scatter",
    "ScatterParameter",
    "ErrorBar",
    "ErrorBarParameter",
    # lining
    "Line",
    "LineBundle",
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
]
