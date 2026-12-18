# Kernels

The l-PDP weights each row of the data by a kernel:
how close the row's own value \(\mathbf{x}_S^{(i)}\) is to the value being explained \(\mathbf{x}_S\).
The kernel and its bandwidth decide how local the explanation is.

## The default kernel

For numerical features, fgx uses the Gaussian kernel of the paper,
normalized to integrate to one
([`NormalizedGaussianKernel`][fgx.mathing.localiting.kerneling.NormalizedGaussianKernel.NormalizedGaussianKernel]):

\[
K_{\mathbf{H}}(\mathbf{x}, \mathbf{x}') =
\det(\mathbf{H})^{-1/2} (2\pi)^{-|S|/2}
\exp\left(-\tfrac{1}{2} (\mathbf{x} - \mathbf{x}')^\top \mathbf{H}^{-1} (\mathbf{x} - \mathbf{x}')\right)
\]

The bandwidth matrix \(\mathbf{H}\) is diagonal, with Silverman's rule of thumb on each feature:

\[
h_j = \left(\frac{4}{(|S| + 2)\, N}\right)^{\frac{1}{|S| + 4}} \sigma_j,
\qquad \mathbf{H}_{jj} = h_j^2
\]

\(N\) is the number of rows, \(\sigma_j\) the sample standard deviation of feature \(j\)
and \(|S|\) the number of features explained together (one in every plot cell).
For one feature, \(h = \left(\frac{4}{3N}\right)^{1/5} \sigma \approx 1.06\, \sigma N^{-1/5}\).

The bandwidth is computed on the rows being explained:
with `DatasetPipeline`, the held-out rows by default.
Read it from the context:

```python
import fgx
from fgx.mathing.localiting import silverman_bandwidth

dataset = fgx.BikeSharingDatasetAsset()
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()
base = pipeline.base_configuration()
temp = fgx.NumericalFeatureConfiguration.from_default(base.dataset, "temp")

context = fgx.ExplanationContext(fgx.ConfigurationContext(base, [temp]))
kernel = context.locality_context.registry.get("kernel")
print(type(kernel).__name__, kernel.bandwidth.widths)  # NormalizedGaussianKernel [3.0633349]
print(silverman_bandwidth(base.dataset[["temp"]].to_numpy()))  # [3.0633349]
```

## Choosing the bandwidth

A narrow kernel follows the data closely and gets noisy.
A wide kernel smooths more and, as it widens, turns the l-PDP into the PDP.
Silverman's rule is a sensible default, not an optimum.
Compare a few bandwidths before trusting a detail of the curve.
`bandwidth_factor` multiplies the Silverman width \(h_j\) (and so \(\mathbf{H}\) by its square):

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)

contexts = {}
for label, factor in (("h / 4", 0.25), ("h (Silverman)", 1.0), ("4 h", 4.0)):
    x1 = fgx.NumericalFeatureConfiguration.from_default(data, "x1", bandwidth_factor=factor)
    contexts[label] = fgx.ExplanationContext(fgx.ConfigurationContext(base, [x1]))

plot = fgx.ExplanationGridPlot(
    contexts, "x1", techniques=["l-PDP-std"], cols="dataset", column_titles=list(contexts)
)
plot.save("bandwidths.png")
```

![l-PDP of the correlated toy data with a quarter, one and four times the Silverman width](../images/kernels_bandwidth.png)

To change the bandwidth of every feature of a plot at once,
pass the factor to the plot instead: `ExplanationGridPlot(context, features, bandwidth_factor=2.0)`.
It applies to the numerical features that the context does not configure;
a configured feature keeps the factor of its configuration.

## Other kernels

`kernel` picks the base kernel of l-PDP:
`"gaussian"` (the paper's, the default), `"epanechnikov"`, `"triangular"` or `"uniform"`.
Like `bandwidth_factor`, it is an option of `ExplanationGridPlot`, for every numerical feature
that the context does not configure,
and of `NumericalFeatureConfiguration` (and its `from_default`), for one feature:

```python
import numpy as np

import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)

# Every feature of the plot
context = fgx.ExplanationContext(fgx.ConfigurationContext(base))
plot = fgx.ExplanationGridPlot(
    context, ["x1", "x2"], techniques=["l-PDP"], kernel="epanechnikov", bandwidth_factor=2.24
)
plot.save("epanechnikov.png")

# One feature, through its configuration
x1 = fgx.NumericalFeatureConfiguration("x1", np.linspace(-3.0, 3.0, 61), kernel="uniform")
context = fgx.ExplanationContext(fgx.ConfigurationContext(base, [x1]))
fgx.ExplanationGridPlot(context, "x1", techniques=["l-PDP"]).save("uniform.png")
```

A cyclic feature wraps the chosen kernel around its period.
Categorical features always use the Aitchison-Aitken kernel ([Feature types](feature-types.md)).

### Bounded kernels

The Epanechnikov, triangular and uniform kernels use the width \(h_j\) as their radius:
a row farther away than \(h_j\) gets no weight.
At the same `bandwidth_factor` they are therefore narrower than the Gaussian,
whose \(h_j\) is a standard deviation.
Their spread matches the Gaussian's at a factor of about
\(\sqrt{5} \approx 2.24\) (Epanechnikov), \(\sqrt{6} \approx 2.45\) (triangular)
and \(\sqrt{3} \approx 1.73\) (uniform), which is why the example above uses 2.24.

Where no row lies within the radius, often in the sparse tails of the data,
the l-PDP is undefined and the plot leaves a gap.
A larger `bandwidth_factor` closes it.

## Custom localities in a grid plot

`ExplanationGridPlot(..., localities=...)` replaces the built-in localities by name:
`"kernel"` (l-PDP), `"marginal"` (m-PDP) and `"uniform"` (PDP).
Each cell explains a single feature, so every locality must be one-dimensional.

```python
import numpy as np

import fgx

dataset = fgx.BikeSharingDatasetAsset()
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()
context = fgx.ExplanationContext(fgx.ConfigurationContext(pipeline.base_configuration()))

temp_kernel = fgx.NormalizedGaussianKernel(fgx.Bandwidth.from_widths(np.array([5.0])))
hum_kernel = fgx.EpanechnikovKernel(fgx.Bandwidth.from_widths(np.array([8.0])))
localities = {"temp": {"kernel": temp_kernel}, "hum": {"kernel": hum_kernel}}
plot = fgx.ExplanationGridPlot(context, ["temp", "hum", "windspeed"], localities=localities)
plot.save("custom_kernels.png")
```

`{feature: {name: locality}}` applies to one feature; `{name: locality}` applies to every feature.
Both forms can be mixed, and per-feature entries win.
A single locality for every feature only makes sense when the features share a scale,
for example the same feature in several datasets (`cols="dataset"`).

`Bandwidth` takes widths or variances; mixing them up squares the bandwidth:

| Constructor | Argument |
|-------------|----------|
| `Bandwidth.from_widths([h1, h2])` | widths \(h_j\) (standard-deviation scale) |
| `Bandwidth.from_diagonal([v1, v2])` | variances \(h_j^2\) |
| `Bandwidth.from_value(v)` | one variance \(h^2\) |
| `Bandwidth.from_silverman(data)` | Silverman's widths of the columns of `data` |
| `Bandwidth.from_std(data, factor)` | `factor` times the standard deviation of each column |

## Cyclic and categorical kernels

Two wrappers adapt any kernel to other feature types.
`ExplanationGridPlot` builds them for you from `cyclic_features` and
`categorical_features` (see [Feature types](feature-types.md));
build them yourself to change the inner kernel.

[`CyclicKernel`][fgx.mathing.localiting.kerneling.CyclicKernel.CyclicKernel] measures distance
around a period:

```python
import numpy as np

import fgx

inner = fgx.NormalizedGaussianKernel(fgx.Bandwidth.from_widths(np.array([1.0])))
month = fgx.CyclicKernel(inner, periods=[12])
print(month.locality(np.array([12.0]), np.array([1.0])))  # same as months 1 and 2
print(month.locality(np.array([1.0]), np.array([2.0])))
```

[`CategoricalKernel`][fgx.mathing.localiting.kerneling.CategoricalKernel.CategoricalKernel]
applies the Aitchison-Aitken weights to category codes.
`levels` is the number of categories \(\gamma\) of each dimension and `lambdas` the smoothing \(\lambda\):

```python
import numpy as np

import fgx

inner = fgx.GaussianKernel(fgx.Bandwidth.from_value(1.0))
island = fgx.CategoricalKernel(inner, levels=[3], lambdas=[1 / 6])
same = island.locality(np.array([0.0]), np.array([0.0]))
other = island.locality(np.array([0.0]), np.array([2.0]))
print(round(same / other, 6))  # 10.0: (1 - 1/6) / (1/6 / 2)
```

The codes are the positions of the categories in the feature configuration
(`CategoricalFeatureConfiguration.encode`).
In a multi-dimensional kernel, `None` marks the dimensions that are not cyclic or not categorical:
`CyclicKernel(kernel, periods=[None, 12])`.

## Localities in the core API

Without plots, register any locality on an `ExplanationContext` and generate with its name.
The locality must span the features the context studies:

```python
import numpy as np

import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
x1 = fgx.NumericalFeatureConfiguration("x1", np.linspace(-3.0, 3.0, 7))
context = fgx.ExplanationContext(fgx.ConfigurationContext(base, [x1]))
context.locality_context.register(
    "very wide", fgx.NormalizedGaussianKernel(fgx.Bandwidth.from_widths(np.array([100.0])))
)

wide = fgx.ExplanationSummary(context.generate("very wide"), "x1").pdp_curve().y
pdp = fgx.ExplanationSummary(context.generate("uniform"), "x1").pdp_curve().y
print(np.abs(wide - pdp).max() < 0.01)  # True: a very wide kernel gives the PDP
```

Any [`Locality`][fgx.mathing.localiting.Locality.Locality] subclass works,
including your own: implement `locality(point1, point2)` and `max_locality()`.
Override `localities(point, references)` with a vectorized version when speed matters.
