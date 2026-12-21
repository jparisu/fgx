# fgx.explaining

Draws explanations. [`ExplanationGridPlot`][fgx.explaining.ExplanationGridPlot.ExplanationGridPlot]
is the main entry point: one cell per technique and feature, plus a distribution row.
Techniques are looked up by name in a registry, so you can add your own.
[`ExplanationSummary`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary]
computes the statistics the plots draw, over any number of studied features;
[`ExplanationSummary1D`][fgx.explaining.summarizing.ExplanationSummary1D.ExplanationSummary1D]
gives them as curves along one feature.

```python
from fgx.explaining import ExplanationGridPlot, Technique, TechniqueRegistry
from fgx.explaining.summarizing import ExplanationSummary, ExplanationSummary1D
```

## Grid plot

::: fgx.explaining.ExplanationGridPlot.ExplanationGridPlot

::: fgx.explaining.FeatureDistributionBox.FeatureDistributionBox

## Techniques

::: fgx.explaining.techniquing.TechniqueRegistry.TechniqueRegistry

::: fgx.explaining.techniquing.TechniqueRegistry.build_default_registry

::: fgx.explaining.techniquing.Technique.Technique

::: fgx.explaining.techniquing.ExpectationTechnique.ExpectationTechnique

::: fgx.explaining.techniquing.PDPTechnique.PDPTechnique

::: fgx.explaining.techniquing.MarginalPDPTechnique.MarginalPDPTechnique

::: fgx.explaining.techniquing.LocalPDPTechnique.LocalPDPTechnique

::: fgx.explaining.techniquing.LocalStdTechnique.LocalStdTechnique

::: fgx.explaining.techniquing.ComparisonTechnique.ComparisonTechnique

::: fgx.explaining.techniquing.RawDataTechnique.RawDataTechnique

::: fgx.explaining.techniquing.StackedClassificationTechnique.StackedClassificationTechnique

::: fgx.explaining.techniquing.ClassDensityTechnique.ClassDensityTechnique

::: fgx.explaining.techniquing.ClassDistributionTechnique.ClassDistributionTechnique

::: fgx.explaining.techniquing.RenderRequest

::: fgx.explaining.techniquing.SummarySource

## Grid binding

::: fgx.explaining.binding.GridBinding.GridBinding

::: fgx.explaining.binding.GridBinding.Coordinate

::: fgx.explaining.binding.PlotDimension.PlotDimension

::: fgx.explaining.binding.TechniqueDimension.TechniqueDimension

::: fgx.explaining.binding.FeatureDimension.FeatureDimension

::: fgx.explaining.binding.DatasetDimension.DatasetDimension

## Summaries

::: fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary

::: fgx.explaining.summarizing.ExplanationSummary1D.ExplanationSummary1D

::: fgx.explaining.summarizing.Curve

::: fgx.explaining.summarizing.ICEBundle

::: fgx.explaining.summarizing.Band

::: fgx.explaining.summarizing.FeatureKind

## 3D distribution surface

::: fgx.explaining.surfacing.FeatureDistributionSurfacePlot.FeatureDistributionSurfacePlot

::: fgx.explaining.surfacing.FeatureDistributionSurface.FeatureDistributionSurface
