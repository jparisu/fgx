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

Pass technique names to `ExplanationGridPlot(..., techniques=[...])`.
Names are case-sensitive; each one also has the aliases listed.

| Name | Aliases | Draws |
|------|---------|-------|
| `PDP` | `pdp` | ICE curves (light blue) and the PDP (navy). |
| `m-PDP` | `mpdp`, `m_pdp`, `marginal-pdp` | m-ICE segments, each limited to its bin (light brown), and the m-PDP (brown), broken at bin edges. |
| `l-PDP` | `lpdp`, `l_pdp`, `local-pdp` | l-ICE curves whose width follows their kernel weight (light green) and the l-PDP (dark green), whose width follows the reliability. |
| `l-PDP-std` | `lpdp-std`, `l-PDP-band` | The l-PDP with shaded bands of one and two weighted standard deviations. |
| `all` | `comparison` | PDP, m-PDP and l-PDP over the data points, in one cell. |
| `raw` | `raw-data`, `scatter` | The model prediction at each row, against the row's feature value. |
| `PDP-class` | `pdp-class` | Stacked class probabilities with the PDP. |
| `l-PDP-class` | `lpdp-class` | Stacked class probabilities with the l-PDP. |
| `class-dist` | `class-density` | Density of the feature per predicted class. |
| `class-violin` | `class-dist-violin` | Per category, one violin per class of the predicted probability. |
| `class-box` | `class-dist-box` | As `class-violin`, with box plots. |

The last five are for classifiers; [Classification](classification.md) covers them.
The default is `["PDP", "l-PDP", "m-PDP"]`.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
context = ExplanationContext(
    ConfigurationContext(RegressionBaseConfiguration(toy_regression_model, data))
)
techniques = ["raw", "PDP", "m-PDP", "l-PDP-std", "all"]
plot = ExplanationGridPlot(
    context, "x1", techniques, rows="feature", cols="technique", column_titles=techniques
)
plot.save("techniques.png")
```

![raw, PDP, m-PDP, l-PDP-std and all for the correlated toy data](../images/techniques.png)

The data is the *Correlation* dataset of the paper: \(x_2\) stays within \(\pi/2\) of \(x_1\),
and the model is \(g(x_1, x_2) = \sin(x_1) + x_2\).
PDP is \(\sin(x_1)\) plus the overall mean of \(x_2\): it ignores that \(x_2\) grows with \(x_1\).
m-PDP and l-PDP follow the data; l-PDP is smooth and m-PDP is not.

## ICE, m-ICE and l-ICE curves

Each thin line is one row \(i\): the prediction \(\hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})\) as \(\mathbf{x}_S\) moves.
PDP draws them all, whole.
m-PDP draws each line only over its own bin.
l-PDP draws each line with a width proportional to its kernel weight,
so a line is visible near the row's own value and fades away from it.
Turn them off with `("l-PDP", {"show_ice": False})`.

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
Any expectation technique can draw the band: `("PDP", {"show_band": True})`.

## Reliability and the normalization factor

The denominator of the l-PDP is the normalization factor

\[
\mathcal{K}_{\mathbf{x}_S} = \sum_i K_{\mathbf{H}}(\mathbf{x}_S, \mathbf{x}_S^{(i)}) \approx N\, p(\mathbf{x}_S),
\]

a kernel density estimate of the feature, times the number of rows \(N\).
fgx calls \(\mathcal{K}_{\mathbf{x}_S} / \max \mathcal{K}\) the *reliability*: \(1\) where the data is densest,
close to \(0\) where few rows support the estimate.

- The l-PDP line is drawn thinner where the reliability is low.
  Turn this off with `("l-PDP", {"reliability_width": False})`.
- `ExplanationGridPlot(..., distribution_reliability=True)` draws \(\mathcal{K}_{\mathbf{x}_S}\) over the histogram
  of the distribution row, in the units of its bars.
- Where \(\mathcal{K}_{\mathbf{x}_S} = 0\) the curve is undefined and fgx leaves a gap.
  With the default Gaussian kernel this does not happen inside the range of the data;
  with m-PDP it happens in empty bins.

## Changing the style

Give a technique as a `(name, params)` pair to override its defaults:

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
context = ExplanationContext(
    ConfigurationContext(RegressionBaseConfiguration(toy_regression_model, data))
)
techniques = [
    ("PDP", {"show_ice": False, "show_band": True}),
    ("l-PDP", {"line_color": "black", "ice_color": "orange", "show_points": True}),
]
ExplanationGridPlot(context, "x1", techniques=techniques).save("styled.png")
```

Common parameters of `PDP`, `m-PDP`, `l-PDP` and `l-PDP-std`:

| Parameter | Effect |
|-----------|--------|
| `show_ice` | Draw the ICE curves. |
| `show_band` | Draw the one- and two-standard-deviation bands. |
| `show_points` | Draw the data points under the curves. |
| `ice_color`, `line_color`, `band_color` | Colors, as matplotlib color names or hex strings. |
| `linewidth` | Width of the mean curve. |
| `reliability_width` | Make the mean curve thinner where the reliability is low. |
| `max_ice` | Draw at most this many ICE curves, evenly spaced over the rows. |

Every technique lists all its parameters and their defaults in `default_params()`:

```python
from fgx.explaining import TechniqueRegistry

print(TechniqueRegistry.get("l-PDP").default_params())
```

## Numbers instead of plots

[`ExplanationSummary`][fgx.coring.summarizing.ExplanationSummary.ExplanationSummary]
gives the values behind every plot.
Build an `ExplanationContext` with the grid you want, generate an explanation for a locality,
and summarize it:

```python
import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.summarizing import ExplanationSummary
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
grid = np.linspace(-3.0, 3.0, 7)
base = RegressionBaseConfiguration(toy_regression_model, data)
x1 = NumericalFeatureConfiguration("x1", grid)
context = ExplanationContext(ConfigurationContext(base, [x1]))

for locality in ("uniform", "marginal", "kernel"):
    summary = ExplanationSummary(context.generate(locality), "x1")
    print(f"{locality:>8}", summary.pdp_curve().y.round(2))
#  uniform [ 0.03 -0.74 -0.67  0.17  1.02  1.08  0.31]
# marginal [-2.27 -2.51 -1.87 -0.15  2.05  2.73  2.36]
#   kernel [-2.18 -2.58 -1.66  0.01  1.79  2.57  2.23]

lpdp = ExplanationSummary(context.generate("kernel"), "x1")
print(lpdp.reliability().round(2))
# [0.49 0.79 0.83 0.96 1.   1.   0.64]
band = lpdp.band("std", k=2.0)  # band.lower and band.upper, one value per grid point
curves = lpdp.ice_curves()      # curves.curves has one row per data row
```

The model runs once, in the first `generate`; the other localities reuse its predictions.
