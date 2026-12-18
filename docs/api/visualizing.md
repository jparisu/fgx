# fgx.visualizing

Backend-agnostic drawing. Every element renders on a matplotlib axes or a
plotly figure through a [`Canvas`][fgx.visualizing.elementing.canvasing.Canvas.Canvas].
The package does not know about explanations; [`fgx.explaining`](explaining.md)
builds on it.

```python
import matplotlib.pyplot as plt

from fgx.visualizing import Color, Line, LineParameter, MatplotlibCanvas

fig, ax = plt.subplots()
canvas = MatplotlibCanvas(ax)
Line(
    x=[0, 1, 2, 3],
    y=[0, 1, 0, 1],
    params=LineParameter(color=Color.from_name("teal"), linewidth=2.0),
).render_matplotlib(canvas)
canvas.save("line.png")
```

## Colors

::: fgx.visualizing.coloring.Color.Color

::: fgx.visualizing.coloring.ColorRegistry.ColorRegistry

## Figures and grids

::: fgx.visualizing.composing.GridShape.GridShape

::: fgx.visualizing.composing.FigureBuilder.FigureBuilder

::: fgx.visualizing.composing.MatplotlibFigureBuilder.MatplotlibFigureBuilder

::: fgx.visualizing.composing.PlotlyFigureBuilder.PlotlyFigureBuilder

::: fgx.visualizing.composing.PanelGrid.PanelGrid

## Canvases

::: fgx.visualizing.elementing.canvasing.Canvas.Canvas

::: fgx.visualizing.elementing.canvasing.MatplotlibCanvas.MatplotlibCanvas

::: fgx.visualizing.elementing.canvasing.PlotlyCanvas.PlotlyCanvas

## Plotters

Composite plots built from the elements below.

::: fgx.visualizing.plotting.LinePlot.LinePlot

::: fgx.visualizing.plotting.MultiLinePlot.MultiLinePlot

::: fgx.visualizing.plotting.LineCloudPlot.LineCloudPlot

::: fgx.visualizing.plotting.WeightedLinePlot.WeightedLinePlot

::: fgx.visualizing.plotting.FilledLinePlot.FilledLinePlot

::: fgx.visualizing.plotting.BandPlot.BandPlot

::: fgx.visualizing.plotting.DistributionPlot.DistributionPlot

::: fgx.visualizing.plotting.GroupedDistributionPlot.GroupedDistributionPlot

::: fgx.visualizing.plotting.RugPlot.RugPlot

::: fgx.visualizing.plotting.ScatterPlot.ScatterPlot

## Elements

### Base classes

::: fgx.visualizing.elementing.basing.DataPlotter.DataPlotter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.basing.DataPlotterParameter.DataPlotterParameter
    options:
      heading_level: 4

### Points

::: fgx.visualizing.elementing.pointing.Point.Point
    options:
      heading_level: 4

::: fgx.visualizing.elementing.pointing.PointParameter.PointParameter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.pointing.Scatter.Scatter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.pointing.ScatterParameter.ScatterParameter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.pointing.ErrorBar.ErrorBar
    options:
      heading_level: 4

::: fgx.visualizing.elementing.pointing.ErrorBarParameter.ErrorBarParameter
    options:
      heading_level: 4

### Lines

::: fgx.visualizing.elementing.lining.Line.Line
    options:
      heading_level: 4

::: fgx.visualizing.elementing.lining.LineParameter.LineParameter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.lining.LineBundle.LineBundle
    options:
      heading_level: 4

::: fgx.visualizing.elementing.lining.SegmentedLine.SegmentedLine
    options:
      heading_level: 4

::: fgx.visualizing.elementing.lining.WeightedWidthLine.WeightedWidthLine
    options:
      heading_level: 4

::: fgx.visualizing.elementing.lining.WeightedWidthLineParameter.WeightedWidthLineParameter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.lining.WeightedOpacityLine.WeightedOpacityLine
    options:
      heading_level: 4

::: fgx.visualizing.elementing.lining.WeightedOpacityLineParameter.WeightedOpacityLineParameter
    options:
      heading_level: 4

### Areas

::: fgx.visualizing.elementing.spanning.Area.Area
    options:
      heading_level: 4

::: fgx.visualizing.elementing.spanning.AreaParameter.AreaParameter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.spanning.AreaUnderCurve.AreaUnderCurve
    options:
      heading_level: 4

::: fgx.visualizing.elementing.spanning.AreaBetweenCurve.AreaBetweenCurve
    options:
      heading_level: 4

::: fgx.visualizing.elementing.spanning.StackedArea.StackedArea
    options:
      heading_level: 4

::: fgx.visualizing.elementing.spanning.StackedAreaParameter.StackedAreaParameter
    options:
      heading_level: 4

### Histograms

::: fgx.visualizing.elementing.histograming.Histogram.Histogram
    options:
      heading_level: 4

::: fgx.visualizing.elementing.histograming.HistogramParameter.HistogramParameter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.histograming.StackedHistogram.StackedHistogram
    options:
      heading_level: 4

::: fgx.visualizing.elementing.histograming.StackedHistogramParameter.StackedHistogramParameter
    options:
      heading_level: 4

### Box and violin plots

::: fgx.visualizing.elementing.boxing.BoxPlot.BoxPlot
    options:
      heading_level: 4

::: fgx.visualizing.elementing.boxing.BoxPlotParameter.BoxPlotParameter
    options:
      heading_level: 4

::: fgx.visualizing.elementing.boxing.ViolinPlot.ViolinPlot
    options:
      heading_level: 4

::: fgx.visualizing.elementing.boxing.ViolinPlotParameter.ViolinPlotParameter
    options:
      heading_level: 4

### Groups

::: fgx.visualizing.elementing.grouping.Collection.Collection
    options:
      heading_level: 4

::: fgx.visualizing.elementing.grouping.Empty.Empty
    options:
      heading_level: 4

## 3D elements

::: fgx.visualizing.surfacing.SurfaceFigureBuilder.SurfaceFigureBuilder

::: fgx.visualizing.surfacing.RidgelinePlot.RidgelinePlot

::: fgx.visualizing.surfacing.RidgeArea.RidgeArea

::: fgx.visualizing.surfacing.WallArea.WallArea

::: fgx.visualizing.surfacing.Line3D.Line3D

::: fgx.visualizing.surfacing.Scatter3D.Scatter3D
