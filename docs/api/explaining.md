# fgx.explaining

Draws explanations. [`ExplanationGridPlot`][fgx.explaining.gridding.ExplanationGridPlot.ExplanationGridPlot]
is the main entry point: a grid of cells that share their axes, one per row of techniques and feature,
plus a distribution row.
Each cell is a [`Canvas`][fgx.explaining.canvasing.Canvas.Canvas]: the techniques of one feature
on one figure, which you can also draw on its own or in a figure of your own.
A technique name stands for a [`Layer`][fgx.explaining.layering.Layer.Layer], one piece of a cell
such as the ICE curves or the mean of a locality.
The names are looked up in a registry, so you can add your own.
[`ExplanationSummary`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary]
computes the statistics the plots draw, over any number of studied features;
[`ExplanationSummary1D`][fgx.explaining.summarizing.ExplanationSummary1D.ExplanationSummary1D]
gives them as curves along one feature.

```python
from fgx.explaining import Canvas, ExplanationGridPlot, IceLayer, Layer, LayerRegistry, MeanLayer
from fgx.explaining.summarizing import ExplanationSummary, ExplanationSummary1D
```

## Grid plot

::: fgx.explaining.gridding.ExplanationGridPlot.ExplanationGridPlot

## Canvas

::: fgx.explaining.canvasing.Canvas.Canvas

## Layers

::: fgx.explaining.layering.LayerRegistry.LayerRegistry

::: fgx.explaining.layering.LayerRegistry.build_default_registry

::: fgx.explaining.layering.Layer.Layer

::: fgx.explaining.layering.IceLayer.IceLayer

::: fgx.explaining.layering.MeanLayer.MeanLayer

::: fgx.explaining.layering.BandLayer.BandLayer

::: fgx.explaining.layering.PointsLayer.PointsLayer

::: fgx.explaining.layering.ClassStackLayer.ClassStackLayer

::: fgx.explaining.layering.ClassDensityLayer.ClassDensityLayer

::: fgx.explaining.layering.ClassDistributionLayer.ClassDistributionLayer

::: fgx.explaining.layering.DistributionLayer.DistributionLayer

## Summaries

::: fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary

::: fgx.explaining.summarizing.ExplanationSummary1D.ExplanationSummary1D

::: fgx.explaining.summarizing.Curve

::: fgx.explaining.summarizing.ICEBundle

::: fgx.explaining.summarizing.Band

::: fgx.explaining.summarizing.FeatureKind
