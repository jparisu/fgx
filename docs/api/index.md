# API reference

fgx is split into packages by role.
Most users only need `fgx.coring`, `fgx.explaining` and, for the bundled data and models, `fgx.datasetting`.

| Package | Role | Main entry points |
|---------|------|-------------------|
| [`fgx.coring`](coring.md) | Builds explanations from a model and a dataset. | `ConfigurationContext`, `ExplanationContext`, `ExplanationSummary` |
| [`fgx.explaining`](explaining.md) | Draws explanations. | `ExplanationGridPlot`, `TechniqueRegistry` |
| [`fgx.datasetting`](datasetting.md) | Datasets, model presets and the training pipeline. | `DatasetPipeline`, `SklearnModelBuilder`, `load_dataset` |
| [`fgx.mathing`](mathing.md) | Kernels, bandwidths, distributions, grids and random numbers. | `NormalizedGaussianKernel`, `Bandwidth`, `RandomGenerator` |
| [`fgx.visualizing`](visualizing.md) | Backend-agnostic drawing on matplotlib and plotly. | `Line`, `MatplotlibCanvas`, `PlotlyCanvas` |
| [`fgx.validating`](validating.md) | Measures how well a locality predicts the model on held-out rows. | `ValidationSuite`, `ValidationRunner` |
| [`fgx.utilizing`](utilizing.md) | Registries and an image helper. | `GenericRegistry`, `trim_white_borders` |

The packages depend on each other in one direction:
`mathing` and `utilizing` at the bottom, then `coring` and `visualizing`,
then `explaining`, `datasetting` and `validating`.
`visualizing` knows nothing about explanations.

Each class lives in a module of the same name,
so its full path repeats the name: `fgx.coring.ExplanationContext.ExplanationContext`.
Import it from its package:

```python
from fgx.coring import ExplanationContext
from fgx.explaining import ExplanationGridPlot
from fgx.mathing.localiting.kerneling import NormalizedGaussianKernel
```
