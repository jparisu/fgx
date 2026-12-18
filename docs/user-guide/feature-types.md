# Feature types

fgx explains three kinds of studied feature: numerical, categorical and cyclic.
The kind decides which values are explained (the grid) and how the l-PDP kernel
measures closeness between two values.

| Kind | Grid | Kernel | How to declare it |
|------|------|--------|-------------------|
| Numerical | 100 evenly spaced values from the minimum to the maximum | Gaussian, Silverman bandwidth | default for numeric columns |
| Categorical | the observed categories | Aitchison-Aitken, smoothing \(\lambda\) | automatic for text, `category` and boolean columns; `categorical_features` for numeric codes |
| Cyclic | as numerical | Gaussian on the shortest distance around the period | `cyclic_features={"mnth": 12}` |

Only the studied feature needs a kind.
The other columns go to the model untouched, whatever their type:
text columns, missing values and anything else your model accepts.

## Numerical features

A numerical feature is explained at `grid_size` evenly spaced values
(100 by default) between its smallest and largest observed value.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

ExplanationGridPlot(context, ["temp", "windspeed"], grid_size=40).save("coarse_grid.png")
```

A larger grid gives smoother curves and calls the model more often:
the model sees `grid_size` × N rows per feature, for N rows of data.

## Categorical features

Text, `category` and boolean columns are categorical.
A categorical feature is explained at each observed category,
and the plots place the categories at x positions 0, 1, 2, ... with their names as ticks.

A numeric column can hold categories too, such as a product code or the year.
Declare it with `categorical_features`:

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

plot = ExplanationGridPlot(
    context,
    ["season", "yr"],
    techniques=["PDP", "l-PDP"],
    categorical_features=["yr"],   # yr holds the years 2011 and 2012
)
plot.save("categories.png")
```

![PDP and l-PDP for the season and year categories](../images/feature_types_categorical.png)

Both PDPs are almost flat. PDP sets every day, winter or summer, to each season in turn,
and the model gets the same information from correlated columns such as `temp` and `days_since_2011`,
so changing `season` or `yr` alone barely moves its predictions.
l-PDP mostly uses the days that really are in each season or year,
and shows the drop in winter and the growth from 2011 to 2012.

### The smoothing \(\lambda\)

The l-PDP kernel of a categorical feature with \(\gamma\) categories is the Aitchison-Aitken kernel
(paper Eq. (10)):

\[
K(x_S, x_S^{(i)}) =
\begin{cases}
1 - \lambda & \text{if } x_S = x_S^{(i)} \\
\lambda / (\gamma - 1) & \text{otherwise}
\end{cases}
\]

| \(\lambda\) | Effect |
|-------------|--------|
| \(0\) | Only rows of the same category count: the mean prediction per category. |
| \(0.1\) | The default. With 3 categories, a row of the same category weighs 18 times more than another. |
| \(1/6\) | The value of the paper's penguins example. With 3 categories, the ratio is 10. |
| \((\gamma - 1)/\gamma\) | Every row weighs the same: the PDP. |

Set \(\lambda\) for every categorical feature with a number,
or per feature with a mapping:

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

plot = ExplanationGridPlot(
    context,
    ["season", "weather"],
    techniques=["PDP", "l-PDP"],
    categorical_smoothing={"season": 0.0, "weather": 0.3},
)
plot.save("smoothing.png")
```

\(\lambda\) must lie between \(0\) and \((\gamma - 1)/\gamma\); fgx raises `ValueError` otherwise.
For classifiers, see how \(\lambda\) enters the violins in [Classification](classification.md#categorical-features).

## Cyclic features

Months, weekdays, hours and angles wrap around: December is next to January.
Give the period of each cyclic feature in `cyclic_features`:

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

plot = ExplanationGridPlot(
    context,
    ["mnth", "weekday"],
    techniques=["l-PDP-std"],
    cyclic_features={"mnth": 12, "weekday": 7},
)
plot.save("cyclic.png")
```

The kernel then measures the distance between two values as the shortest way around the period:
with period 12, months 12 and 1 are at distance 1, and months 2 and 11 at distance 3.
Without it, January has neighbors on one side only: its l-PDP ignores the December days,
and the reliability drops at both ends of the range.
The grid stays the same as for a numerical feature.

The bike-sharing asset declares its cyclic features in its metadata,
so you can pass them on without typing the periods:

```python
from fgx.datasetting import BikeSharingDatasetAsset

metadata = BikeSharingDatasetAsset().metadata()
print(dict(metadata.cyclic_features))  # {'mnth': 12.0, 'weekday': 7.0}
print(metadata.categorical_features)   # ('season', 'holiday', 'workday', 'weather')
```

## Full control with feature configurations

The `ExplanationGridPlot` arguments above build feature configurations for you.
Build them yourself to choose the exact grid,
and put them in the `ConfigurationContext`.
The plot then uses them as they are.

```python
import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
base = pipeline.base_configuration()

month = NumericalFeatureConfiguration("mnth", np.arange(1, 13), period=12)  # whole months only
season = CategoricalFeatureConfiguration.from_default(base.dataset, "season", smoothing=0.0)
temp = NumericalFeatureConfiguration.from_default(base.dataset, "temp", n_points=50)

context = ExplanationContext(ConfigurationContext(base, [month, season, temp]))
ExplanationGridPlot(context, ["mnth", "season", "temp"]).save("configured.png")
```

| Configuration | Grid | Options |
|---------------|------|---------|
| `NumericalFeatureConfiguration(feature, values, period=None)` | the values you give | `period` makes it cyclic |
| `NumericalFeatureConfiguration.from_default(data, feature)` | `n_points` evenly spaced values (100), or the midpoints of `n_bins` bins | `period` |
| `CategoricalFeatureConfiguration(feature, categories, smoothing=0.1)` | the categories you give, in that order | `smoothing` is \(\lambda\) |
| `CategoricalFeatureConfiguration.from_default(data, feature)` | the observed categories, sorted | `smoothing` |

A context that studies several features at once computes their joint l-PDP:
the kernel is the product of one kernel per feature.
`ExplanationGridPlot` always draws one feature per cell,
and uses the configuration of each feature on its own.

## Missing values

The studied feature must not contain missing values: fgx raises `ValueError`.
Other columns may, if the model accepts them.
`DatasetPipeline` drops incomplete rows by default, or fills them with `missing="impute"`
(see [Datasets](datasets.md)).
