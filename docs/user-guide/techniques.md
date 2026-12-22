# Techniques

All techniques start from the same ICE predictions.
For every value \(\mathbf{x}_S\) on the grid of the studied feature and every row \(i\) of the data,
the model is evaluated with the feature forced to that value and the other columns kept as they are:
\(\hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})\).
Each technique then averages these predictions with its own weight per row:

\[
\text{curve}(\mathbf{x}_S) =
\frac{\sum_i w_i(\mathbf{x}_S)\, \hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})}{\sum_i w_i(\mathbf{x}_S)}
\]

| Technique | Weight \(w_i(\mathbf{x}_S)\) of row \(i\) | Locality name |
|-----------|-------------------------------------------|---------------|
| PDP | \(1\) for every row | `"uniform"` |
| m-PDP | \(1\) if \(\mathbf{x}_S^{(i)}\) falls in the same bin as \(\mathbf{x}_S\), \(0\) otherwise | `"marginal"` |
| l-PDP | the kernel \(K_{\mathbf{H}}(\mathbf{x}_S, \mathbf{x}_S^{(i)})\): large when the row's own value is close to \(\mathbf{x}_S\) | `"kernel"` |

PDP treats every row as plausible for every value.
m-PDP keeps only the rows of the same bin, so its curve jumps at bin edges and is noisy in sparse bins.
l-PDP weights rows smoothly by distance, with a Gaussian kernel whose bandwidth follows Silverman's rule
(see [Kernels](kernels.md)).
The [Method](../method.md) page gives the exact equations.

## Names you can pass

Each name draws one piece of a cell, a *layer*, for one locality.
`PDP` is the mean curve, `ICE` the ICE curves under it and `PDP-std` the band around it;
the `m-` and `l-` names do the same for m-PDP and l-PDP.
Names are case-sensitive; each one also has the aliases listed.

| Name | Aliases | Draws |
|------|---------|-------|
| `ICE` | `ice` | Every ICE curve, whole (light blue). |
| `PDP` | `pdp` | The PDP (navy). |
| `PDP-std` | `pdp-std`, `PDP-band` | Shaded bands of one and two standard deviations around the PDP. |
| `m-ICE` | `mice`, `m_ice`, `marginal-ice` | m-ICE segments, each limited to its bin (light brown). |
| `m-PDP` | `mpdp`, `m_pdp`, `marginal-pdp` | The m-PDP (brown), broken at bin edges. |
| `m-PDP-std` | `mpdp-std`, `m-PDP-band` | The bands around the m-PDP. |
| `l-ICE` | `lice`, `l_ice`, `local-ice` | l-ICE curves whose width follows their kernel weight (light green). |
| `l-PDP` | `lpdp`, `l_pdp`, `local-pdp` | The l-PDP (dark green), thinner where the reliability is low. |
| `l-PDP-std` | `lpdp-std`, `l-PDP-band` | The bands around the l-PDP. |
| `raw` | `raw-data`, `scatter` | The model prediction at each row, against the row's feature value. |
| `PDP-class` | `pdp-class` | Stacked class probabilities of the PDP. |
| `l-PDP-class` | `lpdp-class` | Stacked class probabilities of the l-PDP. |
| `class-dist` | `class-density` | Density of the feature per predicted class. |
| `class-violin` | `class-dist-violin` | Per category, one violin per class of the predicted probability. |
| `class-box` | `class-dist-box` | As `class-violin`, with box plots. |
| `distribution` | `feature-distribution` | The histogram and rug of the feature, as in the distribution row. |

The class names (`PDP-class` to `class-box`) are for classifiers;
[Classification](classification.md) covers them.

## Rows of techniques

`ExplanationGridPlot(..., techniques=[...])` (and `ExplanationGridPlot.from_default`) takes a list of rows.
A row is a list of names drawn in one cell, in order, so the first name is drawn at the bottom:
`["l-ICE", "l-PDP"]` draws the l-PDP over its l-ICE curves.
A name alone is a row of one.
The default is `[["ICE", "PDP"], ["l-ICE", "l-PDP"], ["m-ICE", "m-PDP"]]`: each PDP over its ICE curves.
In place of a name, a row can hold a `(name, params)` pair ([Changing the style](#changing-the-style))
or a layer object ([Your own layers](#your-own-layers)).
A [`Canvas`](plotting.md#one-canvas) takes one row: the names of a single cell.

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
techniques = [
    "raw",
    ["ICE", "PDP"],
    ["m-ICE", "m-PDP"],
    ["l-PDP-std", "l-PDP"],
    [("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"],
]
titles = ["raw", "ICE + PDP", "m-ICE + m-PDP", "l-PDP-std + l-PDP", "raw + PDP + m-PDP + l-PDP"]
plot = fgx.ExplanationGridPlot.from_default(
    base, "x1", techniques=techniques, rows="feature", cols="technique", column_titles=titles
)
plot.save("techniques.png")
```

![Five rows of techniques for the correlated toy data: raw, ICE + PDP, m-ICE + m-PDP, l-PDP-std + l-PDP, and the three PDPs over the data](../images/techniques.png)

The data is the *Correlation* dataset of the paper: \(x_2\) stays within \(\pi/2\) of \(x_1\),
and the model is \(g(x_1, x_2) = \sin(x_1) + x_2\).
PDP is \(\sin(x_1)\) plus the overall mean of \(x_2\): it ignores that \(x_2\) grows with \(x_1\).
m-PDP and l-PDP follow the data; l-PDP is smooth and m-PDP is not.

The label of a row is its names joined with ` + `, as in the titles above.
`axis_labels={"l-PDP-std + l-PDP": "l-PDP ± std"}` writes another text in its place.

A list of names is a list of rows: `techniques=["l-PDP-std", "l-PDP"]` draws two rows,
the band alone and the curve alone.
Write `techniques=[["l-PDP-std", "l-PDP"]]` for one row with both.

## ICE, m-ICE and l-ICE curves

Each thin line is one row \(i\): the prediction \(\hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})\) as \(\mathbf{x}_S\) moves.
`ICE` draws them all, whole.
`m-ICE` draws each line only over its own bin.
`l-ICE` draws each line with a width that grows with its kernel weight,
so a line is visible near the row's own value and fades away from it.
Leave the name out of the row to hide them: `["l-PDP"]` is the l-PDP alone.

## Standard deviation band

The ICE predictions at a value \(\mathbf{x}_S\) form a distribution, not only a mean.
`l-PDP-std` shades one and two weighted standard deviations around the l-PDP:

\[
\sigma(\mathbf{x}_S)^2 =
\frac{\sum_i K_{\mathbf{H}}(\mathbf{x}_S, \mathbf{x}_S^{(i)})
\bigl(\hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)}) - \text{l-PDP}(\mathbf{x}_S)\bigr)^2}
{\sum_i K_{\mathbf{H}}(\mathbf{x}_S, \mathbf{x}_S^{(i)})}
\]

A wide band means the model gives very different predictions to rows that share the feature value:
the other features matter there.
The band does not draw the curve: put both in one row, `["l-PDP-std", "l-PDP"]`.
`PDP-std` and `m-PDP-std` draw the band of PDP and m-PDP.
`("l-PDP-std", {"mode": "minmax"})` shades the weighted minimum and maximum instead;
`band_mode="minmax"` does it for every band of a plot.

## Reliability and the normalization factor

The denominator of the l-PDP is the normalization factor

\[
\mathcal{K}_{\mathbf{x}_S} = \sum_i K_{\mathbf{H}}(\mathbf{x}_S, \mathbf{x}_S^{(i)}) \approx N\, p(\mathbf{x}_S),
\]

a kernel density estimate of the feature, times the number of rows \(N\).
fgx calls \(\mathcal{K}_{\mathbf{x}_S} / \max \mathcal{K}\) the *reliability*: \(1\) where the data is densest,
close to \(0\) where few rows support the estimate.

- The l-PDP line is drawn thinner where the reliability is low.
  Turn this off with `("l-PDP", {"width_by_reliability": False})`.
- `ExplanationGridPlot(..., distribution_reliability=True)` draws \(\mathcal{K}_{\mathbf{x}_S}\) over the histogram
  of the distribution row, in the units of its bars
  (`reliability_units`, see [Plotting](plotting.md#the-distribution-row)).
- Where \(\mathcal{K}_{\mathbf{x}_S} = 0\) the curve is undefined and fgx leaves a gap.
  With the default Gaussian kernel it only happens through floating-point underflow,
  when every row is more than about 38 bandwidths away (for example where an outlier stretches the grid);
  an l-PDP there would rest on almost no data.
  It can happen with a [bounded kernel](kernels.md#bounded-kernels) in the sparse tails of the data,
  and with m-PDP in empty bins.

## Changing the style

Give a name as a `(name, params)` pair to override its defaults:

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
techniques = [
    ["PDP-std", "PDP"],
    ["raw", ("l-ICE", {"color": "orange"}), ("l-PDP", {"color": "black"})],
]
fgx.ExplanationGridPlot.from_default(base, "x1", techniques=techniques).save("styled.png")
```

The most used parameters:

| Names | Parameter | Effect |
|-------|-----------|--------|
| `ICE`, `m-ICE`, `l-ICE` | `color` | Color, as a matplotlib color name or hex string. |
| | `alpha` | One opacity for every curve. `None` (the default of `ICE` and `m-ICE`) adapts it to how many curves overlap. |
| | `mode` | `"opacity"`, or `"width"`: the width of each curve follows its weight (the `l-ICE` default). |
| | `min_width`, `max_width` | The widths at weight 0 and 1, in `"width"` mode. |
| | `linewidth` | The width of every curve, in `"opacity"` mode. |
| | `max_lines` | Draw at most this many curves, evenly spaced over the rows. |
| `PDP`, `m-PDP`, `l-PDP` | `color`, `linewidth` | Color and width of the curve. |
| | `width_by_reliability` | Make the curve thinner where the reliability is low (the `l-PDP` default). |
| | `segmented` | Break the curve at bin edges (the `m-PDP` default). |
| `PDP-std`, `m-PDP-std`, `l-PDP-std` | `color`, `alpha` | Color, and opacity of the inner band (the outer one has half). |
| | `mode` | `"std"` (the default) or `"minmax"`. |
| `raw` | `color`, `size`, `alpha` | Color, marker area and opacity of the points. |

Every layer lists all its parameters and their defaults in `default_params()`:

```python
from fgx.explaining import LayerRegistry

print(LayerRegistry.get("l-ICE").default_params())
```

A parameter name that is not listed there raises a `ValueError` that names the valid ones.

## Your own layers

Each name stands for a layer object of [`fgx.explaining`](../api/explaining.md):
`ICE` is `IceLayer("uniform")`, `l-PDP` is `MeanLayer("kernel")`, `m-PDP-std` is `BandLayer("marginal")`
and `raw` is `PointsLayer()`.
A layer object goes wherever a name does, with its parameters as a dict,
and it can draw any locality of the explanation, one of your own included:

```python
import numpy as np

import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import IceLayer, MeanLayer

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
wide = fgx.NormalizedGaussianKernel(fgx.Bandwidth.from_widths(np.array([2.0])))

techniques = [
    ["l-ICE", "l-PDP"],
    [IceLayer("wide", {"alpha": 0.3}), MeanLayer("wide", {"color": "purple"})],
]
plot = fgx.ExplanationGridPlot.from_default(
    base,
    "x1",
    techniques=techniques,
    localities={"wide": wide},
    axis_labels={"IceLayer(wide) + MeanLayer(wide)": "wide l-PDP"},
)
plot.save("wide.png")
```

The label of a layer object is its class and locality, such as `MeanLayer(wide)`.
The standard localities (`"uniform"`, `"marginal"`, `"kernel"`) choose their colors and defaults by name;
any other locality gets greys.

To call a layer by a name, register it and pass the registry to the plot:

```python
from fgx.explaining import build_default_registry

registry = build_default_registry()  # a new registry with the standard names
registry.register("w-PDP", MeanLayer("wide", {"color": "purple"}))
plot = fgx.ExplanationGridPlot.from_default(
    base, "x1", techniques=[["l-PDP", "w-PDP"]], localities={"wide": wide}, registry=registry
)
plot.save("registered.png")
```

`LayerRegistry` is the registry every plot uses by default:
a name registered on it works in every plot.
To draw something no layer draws, subclass
[`Layer`][fgx.explaining.layering.Layer.Layer] and write its `default_params` and `draw`.
If it needs more than its locality (a classifier, a categorical feature),
extend `check` too: canvases and grids call it when they are built, before anything is drawn.

## Numbers instead of plots

[`ExplanationSummary1D`][fgx.explaining.summarizing.ExplanationSummary1D.ExplanationSummary1D]
gives the values behind every plot of one feature.
Build an `ExplanationContext` with the grid you want, generate an explanation for a locality,
and summarize it. The studied feature is read from the explanation:

```python
import numpy as np

import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
x1 = fgx.NumericalFeatureConfiguration("x1", np.linspace(-3.0, 3.0, 7))
context = fgx.ExplanationContext(fgx.ExplanationConfiguration(base, [x1]))

for locality in ("uniform", "marginal", "kernel"):
    summary = fgx.ExplanationSummary1D(context.generate(locality))
    print(f"{locality:>8}", summary.pdp_curve().y.round(2))
#  uniform [ 0.03 -0.74 -0.67  0.17  1.02  1.08  0.31]
# marginal [-2.27 -2.51 -1.87 -0.15  2.05  2.73  2.36]
#   kernel [-2.18 -2.58 -1.66  0.01  1.79  2.57  2.23]

lpdp = fgx.ExplanationSummary1D(context.generate("kernel"))
print(lpdp.reliability().round(2))
# [0.49 0.79 0.83 0.96 1.   1.   0.64]
band = lpdp.band("std", k=2.0)  # band.lower and band.upper, one value per grid point
curves = lpdp.ice_curves()  # curves.curves has one row per data row
```

The model runs once, in the first `generate`; the other localities reuse its predictions.

With several studied features, use
[`ExplanationSummary`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary].
It computes the same statistics at every combination of values and returns them as
[`HyperPlane`][fgx.mathing.dataholding.HyperPlane.HyperPlane]s over the studied features:

```python
x2 = fgx.NumericalFeatureConfiguration("x2", np.linspace(-3.0, 3.0, 5))
pair = fgx.ExplanationContext(fgx.ExplanationConfiguration(base, [x1, x2]))

surface = fgx.ExplanationSummary(pair.generate("kernel"))
print(surface.grid().keys())  # ('x1', 'x2')
print(surface.pdp().shape())  # (7, 5): the l-PDP at every (x1, x2)
lower, upper = surface.band("std", k=2.0)  # two hyperplanes over the same grid
values = surface.pdp().values()  # the numbers, a NumPy array of that shape
```

`ExplanationSummary1D` wraps one of these for a single feature; its
[`summary`][fgx.explaining.summarizing.ExplanationSummary1D.ExplanationSummary1D.summary]
method returns it.
