# API reference

fgx is split into packages by role.
Most users only need `fgx.coring`, `fgx.explaining` and, for the bundled data and models, `fgx.datasetting`.

| Package | Role | Main entry points |
|---------|------|-------------------|
| [`fgx.coring`](coring.md) | Builds explanations from a model and a dataset. | `ExplanationConfiguration`, `ExplanationContext`, `FGXplanation` |
| [`fgx.explaining`](explaining.md) | Draws explanations and computes the statistics they show. | `ExplanationGridPlot`, `Canvas`, `LayerRegistry`, `ExplanationSummary1D` |
| [`fgx.datasetting`](datasetting.md) | Datasets, model presets and the training pipeline. | `DatasetPipeline`, `SklearnModelBuilder`, `load_dataset` |
| [`fgx.mathing`](mathing.md) | Kernels, bandwidths, distributions, grids and random numbers. | `NormalizedGaussianKernel`, `Bandwidth`, `RandomGenerator` |
| [`fgx.visualizing`](visualizing.md) | Backend-agnostic drawing on matplotlib and plotly. | `Line`, `MatplotlibPanel`, `PlotlyPanel` |
| [`fgx.utilizing`](utilizing.md) | Registries and an image helper. | `GenericRegistry`, `trim_white_borders` |

### Work in progress

These packages are private (their names start with `_`) and a work in progress:
their API may change or go away without notice.

| Package | Role | Main entry points |
|---------|------|-------------------|
| [`fgx._validating`](validating.md) | Measures how well a locality predicts the model on held-out rows. | `ValidationSuite`, `ValidationRunner` |
| [`fgx._applying`](applying.md) | One call from data to figure: the engine of the command line and the web app. | `run_application`, `ApplicationConfiguration`, `read_table`, `json_api` |
| [`fgx._commanding`](commanding.md) | The `fgx` command line. | `main` |
| [`fgx.explaining._surfacing`](surfacing.md) | A 3D ridgeline of the prediction distribution along one feature, with its 3D elements in `fgx.visualizing._surfacing`. | `FeatureDistributionSurfacePlot`, `SurfaceFigureBuilder` |

## Dependencies

The packages depend on each other in one direction, from the bottom up:

1. `mathing` and `utilizing`: numbers and helpers, with no knowledge of models or plots.
2. `coring` (explanations) and `visualizing` (drawing). Neither knows about the other.
3. `explaining`, which draws the explanations of `coring` with `visualizing`;
   `datasetting`, which feeds `coring` with data and models;
   and `_validating`, which scores the localities of `coring` on held-out rows.
4. `_applying`, which chains `datasetting` and `explaining` into one call.
5. `_commanding`, the command line on top of `_applying`.
   The [web app](../web-app.md) calls `_applying` through its JSON interface.

## Importing

The most used classes and functions are also available from the top-level package,
and load on first use:

```python
import fgx
from fgx.explaining import ExplanationGridPlot

print(fgx.__version__)
print(fgx.ExplanationGridPlot is ExplanationGridPlot)  # True: the same class
```

They are `ExplanationContext`, `ExplanationConfiguration`, `FGXplanation`,
the base, feature and locality configurations with `default_localities`,
`Canvas`, `ExplanationGridPlot`, `ExplanationSummary` and `ExplanationSummary1D`,
the localities and kernels with `ProductLocality` and `Bandwidth`, `RandomGenerator` and `set_seed`,
and the dataset assets, model builders and catalog functions with `DatasetPipeline`.
`dir(fgx)` lists them.

Everything else is imported from its package.
Each class lives in a module of the same name,
so its full path repeats the name (`fgx.coring.ExplanationContext.ExplanationContext`),
but every package exports its classes:

```python
from fgx.explaining import LayerRegistry
from fgx.mathing.localiting import silverman_bandwidth
from fgx.visualizing import Line, MatplotlibPanel
```
