# fgx.explaining

Draws explanations. [`ExplanationGridPlot`][fgx.explaining.ExplanationGridPlot.ExplanationGridPlot]
is the main entry point: one cell per technique and feature, plus a distribution row.
Techniques are looked up by name in a registry, so you can add your own.

```python
from fgx.explaining import ExplanationGridPlot, Technique, TechniqueRegistry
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

## 3D distribution surface

::: fgx.explaining.surfacing.FeatureDistributionSurfacePlot.FeatureDistributionSurfacePlot

::: fgx.explaining.surfacing.FeatureDistributionSurface.FeatureDistributionSurface
