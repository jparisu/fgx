# Getting Started

```python
import fgx

print(fgx.__version__)
```


```bash
fgx --version
```

## Base Configuration

The `fgx.coring.configuring.basing` package provides the first explanation
configuration primitives for pairing a model callable with a reference dataset:

```python
import numpy as np
import pandas as pd

from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)

dataset = pd.DataFrame({"x": [1.0, 2.0, 3.0]})

classification = ClassificationBaseConfiguration(
    model=lambda X: np.column_stack((X["x"].to_numpy(), X["x"].to_numpy() + 1.0)),
    dataset=dataset,
)
regression = RegressionBaseConfiguration(
    model=lambda X: X["x"].to_numpy() * 2.0,
    dataset=dataset,
)

assert classification.features() == ["x"]
assert classification.classes() == ["class_0", "class_1"]
assert regression.get_real_predictions()["target"].shape == (3,)
```

## Feature Configuration

The `fgx.coring.configuring.featuring` package derives candidate values for
individual studied features:

```python
import pandas as pd

from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)

dataset = pd.DataFrame(
    {
        "color": ["red", "blue", "red", "green"],
        "age": [0.0, 2.0, 4.0, 6.0],
    }
)

categorical = CategoricalFeatureConfiguration.from_default(dataset, "color")
numerical = NumericalFeatureConfiguration.from_default(dataset, "age", n_bins=3)

assert set(categorical.feature_values.tolist()) == {"red", "blue", "green"}
assert numerical.feature_values.shape == (3,)
```

## Configuration Context

The `fgx.coring.configuring.ConfigurationContext` combines a base
configuration with feature-level candidate values to build the virtual dataset
used for explanation calculations:

```python
import numpy as np
import pandas as pd

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

dataset = pd.DataFrame({"age": [10.0, 20.0], "income": [100.0, 200.0]})

base = RegressionBaseConfiguration(
    model=lambda X: X["age"].to_numpy(dtype=float) + X["income"].to_numpy(dtype=float),
    dataset=dataset,
)
context = ConfigurationContext(
    base_configuration=base,
    feature_configurations=[
        NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
        NumericalFeatureConfiguration("income", np.array([5.0, 6.0])),
    ],
)

assert context.get_grid().shape() == (2, 2, 2)
assert context.get_grid_predictions()[1, 1, 0] == {"target": 7.0}
```

## Explanation Context

The top-level `fgx.coring.ExplanationContext` combines configuration,
predictions, and locality weights into an `FGXplanation`:

```python
import numpy as np
import pandas as pd

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 5.0]})

configuration = ConfigurationContext(
    base_configuration=RegressionBaseConfiguration(
        model=lambda X: X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float),
        dataset=dataset,
    ),
    feature_configurations=[
        NumericalFeatureConfiguration("x", np.array([0.0, 1.0])),
    ],
)

explanation = ExplanationContext(configuration).generate("uniform")

assert explanation.predictions.shape() == explanation.localities.shape()
assert explanation.for_point(0).predictions.shape() == (2,)
```

## Datasetting Workflow

The `fgx.datasetting` package adds a concise dataset-to-pipeline-to-explanation
path on top of the existing `coring` API:

```python
import numpy as np
from sklearn.linear_model import LinearRegression

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import DatasetPipeline
from fgx.datasetting.modeling import SklearnModelBuilder
from fgx.datasetting.regressing import ToyRegressionDatasetAsset

dataset_asset = ToyRegressionDatasetAsset(
    n_samples=25,
    n_features=2,
    noise=0.1,
    random_state=42,
)
pipeline = DatasetPipeline(
    dataset_asset=dataset_asset,
    model_builder=SklearnModelBuilder(LinearRegression()),
).fit()

base_configuration = pipeline.base_configuration()
feature_name = dataset_asset.columns()[0]
feature_values = dataset_asset.feature_dataframe()[feature_name].to_numpy(dtype=float)

configuration_context = ConfigurationContext(
    base_configuration=base_configuration,
    feature_configurations=[
        NumericalFeatureConfiguration(feature_name, np.asarray(feature_values[:2], dtype=float)),
    ],
)
explanation = ExplanationContext(configuration_context).generate("uniform")

assert explanation.predictions.shape() == explanation.localities.shape()
```

## Locality Primitives

The `fgx.mathing.localiting` package provides a small locality interface and
two concrete implementations for quick experiments. It also exposes
`silverman_bandwidth(...)`, which returns the per-dimension Silverman widths
used by the default kernel and marginal binning helpers:

```python
import numpy as np

from fgx.mathing.localiting import DeltaLocality, UniformLocality, silverman_bandwidth

point1 = np.array([0.0, 0.0])
point2 = np.array([0.1, 0.1])
data = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]])

uniform = UniformLocality(0.5)
delta = DeltaLocality(0.2)
widths = silverman_bandwidth(data)

assert uniform(point1, point2) == 0.5
assert delta(point1, point2) == 1.0
assert widths.shape == (2,)
```

## Kernel Locality

The `fgx.mathing.localiting.kerneling` package adds distance-aware locality
functions driven by an immutable bandwidth matrix:

```python
import numpy as np

from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel, UniformKernel

point1 = np.array([0.0, 0.0])
point2 = np.array([1.0, 2.0])
bandwidth = Bandwidth.from_diagonal(np.array([1.0, 4.0]))

gaussian = GaussianKernel(bandwidth)
box = UniformKernel(bandwidth)

assert gaussian(point1, point2) > 0.0
assert box(point1, point2) == 0.0
```

`Kernel.locality()` also accepts an explicit `bandwidth=` override when a
single comparison should use a different scaling matrix than the kernel's
default. Both `locality()` and `max_locality()` are normalized by the active
bandwidth through the factor `|H|^(-1/2)`.

## Marginal Locality

The `fgx.mathing.localiting.marginalizing` package discretizes each feature
dimension into bins and compares points through bin co-location:

```python
import numpy as np

from fgx.mathing.localiting.marginalizing import (
    BinLimits,
    DimensionIndependence,
    Limits,
    MarginalLocality,
)

data = np.array(
    [
        [0.0, 0.0],
        [1.0, 2.0],
        [2.0, 4.0],
        [3.0, 6.0],
    ]
)

locality = MarginalLocality.from_distance(
    data=data,
    distance=np.array([1.0, 2.0]),
    smoothness=0.3,
    dimension_independence=DimensionIndependence.ADDITION,
    limits=Limits.EXTENDED,
)

score = locality(np.array([-0.5, 0.8]), np.array([0.2, 3.0]))
assert 0.0 <= score <= 1.0

bin_limits = BinLimits.from_silverman(data)
reused_locality = MarginalLocality.from_bin_limits(bin_limits, smoothness=0.3)
assert reused_locality(np.array([0.1, 0.2]), np.array([0.2, 0.4])) == 1.0
```

- `smoothness` sets the value returned when points are in different bins.
- `dimension_independence` controls whether dimensions combine by average or product.
- `limits` controls out-of-range behavior (`zero`, `last`, `extended`).
- `BinLimits` lets you reuse breakpoint arrays when multiple components need the
  same discretization.

## Random Generation

The `fgx.mathing.randoming` package provides a seeded random number generator
that keeps all random operations reproducible and isolated from global state:

```python
from fgx.mathing.randoming import RandomGenerator

# Deterministic generator — default seed is 42
rng = RandomGenerator(seed=0)

# Primitive sampling
floats = rng.rand(5)          # [float, ...]  in [0.0, 1.0)
n = rng.randint(0, 10)        # int in [0, 10)

# Container operations
ordered = [3, 1, 4, 1, 5, 9]
shuffled = rng.shuffle(ordered)       # new list, original unchanged
item = rng.choose(ordered)            # single random element
subset = rng.samples(ordered, values=3)  # 3 elements without replacement

# Distribution sampling
gauss = rng.gaussian(mean=0.0, stddev=1.0, n=100)
unif = rng.uniform(a=0.0, b=1.0, n=100)
exp = rng.exponential(rate=2.0, n=100)

# Restore reproducibility at any point
rng.reset()   # resets to the state after the last set_seed call
```

Pass `seed=None` to draw a seed from a non-deterministic source (`os.urandom`)
so the run is random but the generated seed can be logged for reproduction:

```python
rng = RandomGenerator(seed=None)
```

## Parametric Distributions

The `fgx.mathing.distributing` package defines a common `Distribution`
interface, and `fgx.mathing.distributing.parametrizing` provides the first
analytic univariate implementations:

```python
import numpy as np

from fgx.mathing.distributing.parametrizing import (
    ExponentialDistribution,
    GaussianDistribution,
    UniformDistribution,
)
from fgx.mathing.randoming import RandomGenerator

gaussian = GaussianDistribution(mean=0.0, variance=1.0)
uniform = UniformDistribution(lower=-1.0, upper=1.0)
exponential = ExponentialDistribution(rate=2.0)

assert gaussian.max_pdf() == gaussian.pdf(np.array([0.0]))
assert uniform.cdf(np.array([0.0])) == 0.5
assert exponential.pdf(np.array([-1.0])) == 0.0

points = np.array([-1.0, 0.0, 1.0])
pdfs = gaussian.pdfs(points)      # shape: (3,)
samples = gaussian.sample(4, RandomGenerator(seed=7))  # shape: (4, 1)
```

Each parametric class also provides a `from_samples(...)` constructor for
basic fitting from univariate data:

```python
fitted = GaussianDistribution.from_samples(np.array([1.0, 3.0, 5.0, 7.0]))

assert np.allclose(fitted.mean(), np.array([4.0]))
assert fitted.sample(3, RandomGenerator(seed=0)).shape == (3, 1)
```

## Empirical Sampling Distributions

The `fgx.mathing.distributing.sampling` package provides empirical
distributions backed by stored samples:

```python
import numpy as np

from fgx.mathing.distributing.sampling import (
    HistogramDistribution,
    KDEDistribution,
    WeightedHistogramDistribution,
)
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.mathing.randoming import RandomGenerator

samples = np.array([0.1, 0.2, 0.9])

histogram = HistogramDistribution(
    samples=samples,
    locality=MarginalLocality(bin_limits=[np.array([0.0, 0.5, 1.0])]),
)
kde = KDEDistribution(
    samples=samples,
    kernel=GaussianKernel(Bandwidth.from_value(1.0)),
)
weighted = WeightedHistogramDistribution(
    samples=samples,
    locality=MarginalLocality(bin_limits=[np.array([0.0, 0.5, 1.0])]),
    weights=np.array([1.0, 3.0, 1.0]),
)

assert histogram.pdf(np.array([0.15])) > histogram.pdf(np.array([0.75]))
assert kde.cdf(np.array([0.2])) >= 0.0
assert weighted.max_weight() == 3.0

resampled = kde.sample(4, RandomGenerator(seed=5))
assert resampled.shape == (4, 1)
```

For histogram-based distributions, the configured `MarginalLocality` must
define bins that cover the stored sample corpus.

## Visualizing Colors

The `fgx.visualizing` package exposes a small color API plus a runtime registry
for project-specific named colors:

```python
from fgx.visualizing import Color, ColorRegistry

ColorRegistry().register("brand", (0.2, 0.3, 0.4, 0.9))

brand = Color.from_name("brand")
accent = Color.from_name("red")  # falls back to matplotlib named colors

assert brand.to_hex() == "#334c66e6"
assert accent.to_rgb() == (255, 0, 0)
```
