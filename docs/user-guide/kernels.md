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
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.mathing.localiting import silverman_bandwidth

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
base = pipeline.base_configuration()
temp = NumericalFeatureConfiguration.from_default(base.dataset, "temp")

context = ExplanationContext(ConfigurationContext(base, [temp]))
kernel = context.locality_context.registry.get("kernel")
print(type(kernel).__name__, kernel.bandwidth.widths)  # NormalizedGaussianKernel [3.0633349]
print(silverman_bandwidth(base.dataset[["temp"]].to_numpy()))  # [3.0633349]
```

## Choosing the bandwidth

A narrow kernel follows the data closely and gets noisy.
A wide kernel smooths more and, as it widens, turns the l-PDP into the PDP.
Silverman's rule is a sensible default, not an optimum.
Compare a few bandwidths before trusting a detail of the curve:

```python
import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot
from fgx.mathing.localiting import silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
x1 = NumericalFeatureConfiguration.from_default(data, "x1")
h = silverman_bandwidth(data[["x1"]].to_numpy())[0]

contexts = {}
for label, factor in (("h / 4", 0.25), ("h (Silverman)", 1.0), ("4 h", 4.0)):
    context = ExplanationContext(ConfigurationContext(base, [x1]))
    kernel = NormalizedGaussianKernel(Bandwidth.from_widths(np.array([factor * h])))
    context.locality_context.registry.remove("kernel")
    context.locality_context.register("kernel", kernel)
    contexts[label] = context

plot = ExplanationGridPlot(
    contexts, "x1", techniques=["l-PDP-std"], cols="dataset", column_titles=list(contexts)
)
plot.save("bandwidths.png")
```

![l-PDP of the correlated toy data with a quarter, one and four times the Silverman width](../images/kernels_bandwidth.png)

`Bandwidth` takes widths or variances; mixing them up squares the bandwidth:

| Constructor | Argument |
|-------------|----------|
| `Bandwidth.from_widths([h1, h2])` | widths \(h_j\) (standard-deviation scale) |
| `Bandwidth.from_diagonal([v1, v2])` | variances \(h_j^2\) |
| `Bandwidth.from_value(v)` | one variance \(h^2\) |
| `Bandwidth.from_silverman(data)` | Silverman's widths of the columns of `data` |
| `Bandwidth.from_std(data, factor)` | `factor` times the standard deviation of each column |

## Kernel and bandwidth options

Two options change the l-PDP kernel without building it yourself.
`kernel` picks the base kernel: `"gaussian"` (the paper's, the default),
`"epanechnikov"`, `"triangular"` or `"uniform"`.
`bandwidth_factor` multiplies the Silverman width \(h_j\) of each feature
(so \(\mathbf{H}\) by its square).
Cyclic and categorical features keep their wrappers around the chosen kernel.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
context = ExplanationContext(ConfigurationContext(base))

plot = ExplanationGridPlot(
    context, ["x1", "x2"], techniques=["l-PDP"], kernel="epanechnikov", bandwidth_factor=2.24
)
plot.save("epanechnikov.png")
```

`ExplanationGridPlot` applies them to the features the context does not configure.
A configured feature takes them from its configuration:
`NumericalFeatureConfiguration.from_default(data, "x1", kernel="uniform", bandwidth_factor=2.0)`.

The bounded kernels use the width \(h_j\) as their radius:
they give no weight beyond it.
With `bandwidth_factor=1` they are therefore narrower than the Gaussian.
Their spread matches the Gaussian's at a factor of about
\(\sqrt{5} \approx 2.24\) (Epanechnikov), \(\sqrt{6} \approx 2.45\) (triangular)
and \(\sqrt{3} \approx 1.73\) (uniform).

## Custom localities in a grid plot

`ExplanationGridPlot(..., localities=...)` replaces the built-in localities by name:
`"kernel"` (l-PDP), `"marginal"` (m-PDP) and `"uniform"` (PDP).
Each cell explains a single feature, so every locality must be one-dimensional.

```python
import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    EpanechnikovKernel,
    NormalizedGaussianKernel,
)

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

localities = {
    "temp": {"kernel": NormalizedGaussianKernel(Bandwidth.from_widths(np.array([5.0])))},
    "hum": {"kernel": EpanechnikovKernel(Bandwidth.from_widths(np.array([8.0])))},
}
plot = ExplanationGridPlot(context, ["temp", "hum", "windspeed"], localities=localities)
plot.save("custom_kernels.png")
```

`{feature: {name: locality}}` applies to one feature; `{name: locality}` applies to every feature.
Both forms can be mixed, and per-feature entries win.
A single locality for every feature only makes sense when the features share a scale,
for example the same feature in several datasets (`cols="dataset"`).

Kernels with bounded support (`EpanechnikovKernel`, `TriangularKernel`, `UniformKernel`)
give a zero weight to every row farther than the bandwidth.
Where no row is that close, the l-PDP is undefined and the plot leaves a gap.

## Cyclic and categorical kernels

Two wrappers adapt any kernel to other feature types.
`ExplanationGridPlot` builds them for you from `cyclic_features` and
`categorical_features` (see [Feature types](feature-types.md));
build them yourself to change the inner kernel.

[`CyclicKernel`][fgx.mathing.localiting.kerneling.CyclicKernel.CyclicKernel] measures distance
around a period:

```python
import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, CyclicKernel, NormalizedGaussianKernel

month = CyclicKernel(NormalizedGaussianKernel(Bandwidth.from_widths(np.array([1.0]))), periods=[12])
print(month.locality(np.array([12.0]), np.array([1.0])))  # same as months 1 and 2
print(month.locality(np.array([1.0]), np.array([2.0])))
```

[`CategoricalKernel`][fgx.mathing.localiting.kerneling.CategoricalKernel.CategoricalKernel]
applies the Aitchison-Aitken weights to category codes.
`levels` is the number of categories \(\gamma\) of each dimension and `lambdas` the smoothing \(\lambda\):

```python
import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, CategoricalKernel, GaussianKernel

inner = GaussianKernel(Bandwidth.from_value(1.0))
island = CategoricalKernel(inner, levels=[3], lambdas=[1 / 6])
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

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.summarizing import ExplanationSummary
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
x1 = NumericalFeatureConfiguration("x1", np.linspace(-3.0, 3.0, 7))
context = ExplanationContext(
    ConfigurationContext(RegressionBaseConfiguration(toy_regression_model, data), [x1])
)
context.locality_context.register(
    "very wide", NormalizedGaussianKernel(Bandwidth.from_widths(np.array([100.0])))
)

wide = ExplanationSummary(context.generate("very wide"), "x1").pdp_curve().y
pdp = ExplanationSummary(context.generate("uniform"), "x1").pdp_curve().y
print(np.abs(wide - pdp).max() < 0.01)  # True: a very wide kernel gives the PDP
```

Any [`Locality`][fgx.mathing.localiting.Locality.Locality] subclass works,
including your own: implement `locality(point1, point2)` and `max_locality()`.
Override `localities(point, references)` with a vectorized version when speed matters.
