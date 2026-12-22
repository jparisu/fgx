# fgx.visualizing

Backend-agnostic drawing. Every element renders on a matplotlib axes or a
plotly figure through a [`Panel`][fgx.visualizing.elementing.paneling.Panel.Panel].
The package does not know about explanations; [`fgx.explaining`](explaining.md)
builds on it.

```python
import matplotlib.pyplot as plt

from fgx.visualizing import Color, Line, LineParameter, MatplotlibPanel

fig, ax = plt.subplots()
panel = MatplotlibPanel(ax)
Line(
    x=[0, 1, 2, 3],
    y=[0, 1, 0, 1],
    params=LineParameter(color=Color.from_name("teal"), linewidth=2.0),
).render_matplotlib(panel)
panel.save("line.png")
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

::: fgx.visualizing.composing.MatplotlibPanelGrid.MatplotlibPanelGrid

::: fgx.visualizing.composing.PlotlyPanelGrid.PlotlyPanelGrid

## Panels

::: fgx.visualizing.elementing.paneling.Panel.Panel

::: fgx.visualizing.elementing.paneling.MatplotlibPanel.MatplotlibPanel

::: fgx.visualizing.elementing.paneling.PlotlyPanel.PlotlyPanel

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

::: fgx.visualizing.elementing.pointing.Rug.Rug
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

::: fgx.visualizing.elementing.lining.LineCloud.LineCloud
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

::: fgx.visualizing.elementing.grouping.GroupedDistribution.GroupedDistribution
    options:
      heading_level: 4
