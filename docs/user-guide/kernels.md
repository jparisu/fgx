# Kernels

The l-PDP weights each row of the data by a kernel:
how close the row's own value \(\mathbf{x}_S^{(i)}\) is to the value being explained \(\mathbf{x}_S\).
The kernel and its bandwidth decide how local the explanation is.

Kernels are localities, and localities are part of the configuration of an explanation:
an [`ExplanationConfiguration`][fgx.coring.configuring.ExplanationConfiguration.ExplanationConfiguration]
holds the model and data, the studied features, and its localities by name.
Without localities it gets three defaults:
`"uniform"` (PDP), `"marginal"` (m-PDP) and `"kernel"` (l-PDP).

## The default kernel

For numerical features, fgx uses the Gaussian kernel of the paper,
normalized to integrate to one
([`NormalizedGaussianKernel`][fgx.mathing.localiting.kerneling.NormalizedGaussianKernel.NormalizedGaussianKernel]):

\[
K_{\mathbf{H}}(\mathbf{x}, \mathbf{x}') =
\det(\mathbf{H})^{-1/2} (2\pi)^{-|S|/2}
\exp\left(-\tfrac{1}{2} (\mathbf{x} - \mathbf{x}')^\top \mathbf{H}^{-1} (\mathbf{x} - \mathbf{x}')\right)
\]

The bandwidth matrix \(\mathbf{H}\) is diagonal, so the kernel is a product of one kernel per feature,
with Silverman's rule of thumb on each feature:

\[
h_j = \left(\frac{4}{(|S| + 2)\, N}\right)^{\frac{1}{|S| + 4}} \sigma_j,
\qquad \mathbf{H}_{jj} = h_j^2
\]

\(N\) is the number of rows, \(\sigma_j\) the sample standard deviation of feature \(j\)
and \(|S|\) the number of features explained together (one in every plot cell).
For one feature, \(h = \left(\frac{4}{3N}\right)^{1/5} \sigma \approx 1.06\, \sigma N^{-1/5}\).

The bandwidth is computed on the rows being explained:
with `DatasetPipeline`, the held-out rows by default.
Read it from the configuration:

```python
import fgx
from fgx.mathing.localiting import silverman_bandwidth

dataset = fgx.BikeSharingDatasetAsset()
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()
base = pipeline.base_configuration()
temp = fgx.NumericalFeatureConfiguration.from_default(base.dataset, "temp")

configuration = fgx.ExplanationConfiguration(base, [temp])
kernel = configuration.locality("kernel").locality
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

x1 = fgx.NumericalFeatureConfiguration.from_default(data, "x1")
contexts = {}
for label, factor in (("h / 4", 0.25), ("h (Silverman)", 1.0), ("4 h", 4.0)):
    localities = fgx.default_localities(data, [x1], bandwidth_factor=factor)
    configuration = fgx.ExplanationConfiguration(base, [x1], localities)
    contexts[label] = fgx.ExplanationContext(configuration)

plot = fgx.ExplanationGridPlot(
    contexts, techniques=[["l-PDP-std", "l-PDP"]], cols="dataset", column_titles=list(contexts)
)
plot.save("bandwidths.png")
```

![l-PDP of the correlated toy data with a quarter, one and four times the Silverman width](../images/kernels_bandwidth.png)

Each context here explains `x1` with its own localities, and the plot draws one column per context.
To change the bandwidth of every feature of a plot at once,
pass the factor to the default builder instead:
`ExplanationGridPlot.from_default(base, features, bandwidth_factor=2.0)`.

## Other kernels

`kernel` picks the kernel of l-PDP: a kernel class.
The paper's [`NormalizedGaussianKernel`][fgx.mathing.localiting.kerneling.NormalizedGaussianKernel.NormalizedGaussianKernel]
is the default; the library also has the bounded
[`EpanechnikovKernel`][fgx.mathing.localiting.kerneling.EpanechnikovKernel.EpanechnikovKernel],
[`TriangularKernel`][fgx.mathing.localiting.kerneling.TriangularKernel.TriangularKernel] and
[`UniformKernel`][fgx.mathing.localiting.kerneling.UniformKernel.UniformKernel].
Like `bandwidth_factor`, it is an option of `ExplanationGridPlot.from_default` for every numerical feature,
and of `default_localities` and `LocalityConfiguration.from_kernel` for one configuration:

```python
import numpy as np

import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)

# Every feature of the plot
plot = fgx.ExplanationGridPlot.from_default(
    base, ["x1", "x2"], techniques=["l-PDP"], kernel=fgx.EpanechnikovKernel, bandwidth_factor=2.24
)
plot.save("epanechnikov.png")

# One explanation, through its localities
x1 = fgx.NumericalFeatureConfiguration("x1", np.linspace(-3.0, 3.0, 61))
localities = fgx.default_localities(data, [x1], kernel=fgx.UniformKernel)
context = fgx.ExplanationContext(fgx.ExplanationConfiguration(base, [x1], localities))
fgx.ExplanationGridPlot(context, techniques=["l-PDP"]).save("uniform.png")
```

Your own kernel works the same way: subclass
[`Kernel`][fgx.mathing.localiting.kerneling.Kernel.Kernel] (or `DegeneratedKernel`)
and pass the class. fgx builds it with the Silverman bandwidth of each feature:

```python
import numpy as np

import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.mathing.localiting.kerneling import Kernel


class LaplaceKernel(Kernel):
    """exp(-d) / 2: heavier tails than the Gaussian."""

    def _apply(self, distance: float) -> float:
        return float(np.exp(-distance) / 2.0)

    def _max_locality(self) -> float:
        return 0.5

    def _density_normalization(self, dimension: int) -> float:
        return 1.0


data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
plot = fgx.ExplanationGridPlot.from_default(base, "x1", techniques=["l-PDP"], kernel=LaplaceKernel)
plot.save("laplace.png")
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

`ExplanationGridPlot.from_default(..., localities=...)` replaces the default localities by name:
`"kernel"` (l-PDP), `"marginal"` (m-PDP) and `"uniform"` (PDP).
Each cell explains a single feature, so every locality must be one-dimensional.

```python
import numpy as np

import fgx

dataset = fgx.BikeSharingDatasetAsset()
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()
base = pipeline.base_configuration()

temp_kernel = fgx.NormalizedGaussianKernel(fgx.Bandwidth.from_widths(np.array([5.0])))
hum_kernel = fgx.EpanechnikovKernel(fgx.Bandwidth.from_widths(np.array([8.0])))
localities = {"temp": {"kernel": temp_kernel}, "hum": {"kernel": hum_kernel}}
plot = fgx.ExplanationGridPlot.from_default(
    base, ["temp", "hum", "windspeed"], localities=localities
)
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
`LocalityConfiguration.from_kernel` builds them for you from `periods` and the categorical features,
and so do `default_localities` and `ExplanationGridPlot.from_default` (from `cyclic_features` and
`categorical_features`, see [Feature types](feature-types.md));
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

## Several features

An explanation may study several features at once: it answers
"what does the model predict for rows close to \((x_1, x_2)\)?".
Every locality then compares points of all the studied features, in their order.
The default `"kernel"` is the product of one kernel per feature,
each with its Silverman width (\(|S|\) counts the numerical features).
A cyclic feature gets its cyclic kernel and a categorical feature its Aitchison-Aitken factor,
so any mix of features works.

To let the kernel follow correlated features, give it the full covariance with
[`LocalityConfiguration.from_covariance`][fgx.coring.configuring.localiting.LocalityConfiguration.LocalityConfiguration.from_covariance]:
\(\mathbf{H} = s^2 \, \Sigma\), with \(\Sigma\) the sample covariance and \(s\) Silverman's factor,
so its diagonal is the default widths.
Only numerical features have a covariance:
[`from_product`][fgx.coring.configuring.localiting.LocalityConfiguration.LocalityConfiguration.from_product]
multiplies it with the localities of the other features.

```python
import fgx

dataset = fgx.BikeSharingDatasetAsset()
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()
base = pipeline.base_configuration()
data = base.dataset

temp = fgx.NumericalFeatureConfiguration.from_default(data, "temp", grid_size=20)
hum = fgx.NumericalFeatureConfiguration.from_default(data, "hum", grid_size=20)
season = fgx.CategoricalFeatureConfiguration.from_default(data, "season")
features = [temp, hum, season]

localities = fgx.default_localities(data, features)
joint = fgx.LocalityConfiguration.from_covariance(data, [temp, hum])
seasons = fgx.LocalityConfiguration.from_kernel(data, [season], smoothing=0.0)
localities["joint"] = fgx.LocalityConfiguration.from_product([joint, seasons])

context = fgx.ExplanationContext(fgx.ExplanationConfiguration(base, features, localities))
explanation = context.generate("joint")
print(explanation.predictions.shape())  # 20 temp x 20 hum x 4 seasons x rows
```

## Localities in the core API

A locality configuration is one locality and the names of the features it compares, in order.
Build one from any [`Locality`][fgx.mathing.localiting.Locality.Locality]
and put it in the localities of the configuration, under any name:

```python
import numpy as np

import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
x1 = fgx.NumericalFeatureConfiguration("x1", np.linspace(-3.0, 3.0, 7))

localities = fgx.default_localities(data, [x1])
wide = fgx.NormalizedGaussianKernel(fgx.Bandwidth.from_widths(np.array([100.0])))
localities["very wide"] = fgx.LocalityConfiguration(["x1"], wide)
context = fgx.ExplanationContext(fgx.ExplanationConfiguration(base, [x1], localities))

wide = fgx.ExplanationSummary1D(context.generate("very wide")).pdp_curve().y
pdp = fgx.ExplanationSummary1D(context.generate("uniform")).pdp_curve().y
print(np.abs(wide - pdp).max() < 0.01)  # True: a very wide kernel gives the PDP
```

The configuration checks that every locality compares its studied features, in the same order.
A mapping of localities replaces the defaults: give only the ones you need.

Any [`Locality`][fgx.mathing.localiting.Locality.Locality] subclass works,
including your own: implement `locality(point1, point2)` and `max_locality()`.
Override `localities(point, references)` with a vectorized version when speed matters,
and `dimension` when the locality is built for a fixed number of features.
