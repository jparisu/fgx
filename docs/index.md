# fgx

fgx shows how a machine learning model responds to one feature at a time.
It draws partial dependence plots (PDP), individual conditional expectation (ICE) curves,
their binned variants (m-PDP, m-ICE),
and the local partial dependence plot (l-PDP) with its l-ICE curves.
It works with any model that takes a pandas DataFrame and returns a NumPy array,
for regression and for classification.

PDP answers "what does the model predict when this feature takes this value?"
by forcing the feature to the value in every row of the data and averaging the predictions.
When features are correlated, many of those rows never happen in reality:
a bike-sharing model is asked about January days with July temperatures.
PDP gives them the same weight as real rows, and the curve can say nothing,
or the wrong thing, about the model on real data.

l-PDP keeps the same question and the same ICE curves,
but weights each row by how close its own feature value is to the value being explained,
with a kernel density estimate.
The curve follows the data, the shaded band shows how much the predictions spread,
and the line gets thinner where few rows support it.
With an infinitely wide kernel, l-PDP is the PDP.

![PDP, m-PDP and l-PDP of a random forest on the bike-sharing data. PDP is flat over the months; m-PDP and l-PDP show the winter drop.](images/example_bike_sharing.png)

*PDP (top), m-PDP (second) and l-PDP with one and two standard deviations (third) of a random forest
trained on the bike-sharing data, explained on its test rows (grey points).
m-PDP averages only the rows whose value falls in the same bin.
The bottom row is the distribution of each feature, with its kernel density estimate.
Month is cyclic, so December and January are neighbors.*

The code of the figure:

```python
import numpy as np

import fgx

features = [
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workday",
    "weather",
    "temp",
    "hum",
    "windspeed",
    "days_since_2011",
]
dataset = fgx.BikeSharingDatasetAsset(features=features)
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()

month = fgx.NumericalFeatureConfiguration("mnth", np.arange(1, 13, dtype=float))  # whole months
base = pipeline.base_configuration("test")

points = ("raw", {"size": 12.0, "alpha": 0.4})  # the test rows, under the curves
plot = fgx.ExplanationGridPlot.from_default(
    base,
    ["temp", "hum", month],
    cyclic_features={"mnth": 12},  # December and January are one month apart
    techniques=[
        [points, "ICE", "PDP"],
        [points, "m-ICE", "m-PDP"],
        [points, "l-PDP-std", "l-PDP"],
    ],
    distribution_pdf=True,
    grid_size=120,
    shared_y="all",
    legend_cell=None,
    width=12.0,
    height=8.8,
    axis_font_size=13,
    axis_labels={
        "raw + ICE + PDP": "PDP",
        "raw + m-ICE + m-PDP": "m-PDP",
        "raw + l-PDP-std + l-PDP": "l-PDP ± std",
    },
    feature_ticks={"mnth": {2: "Feb", 5: "May", 8: "Aug", 11: "Nov"}},
)
plot.save("bike_sharing.png")
```

Each row of `techniques` lists what one row of cells draws, bottom first:
the data points, the ICE curves or the band, and the curve on top
([Techniques](user-guide/techniques.md#rows-of-techniques)).

## Where to go next

- [Installation](installation.md): install from GitHub, with optional extras.
- [Quickstart](quickstart.md): a regression and a classification example in ten lines each,
  and how to explain your own model.
- [User guide](user-guide/techniques.md): the techniques, feature types, kernels, classification and plotting options.
- [Method](method.md): the equations of the paper and the code that implements each one.
- [Reproducing the paper](paper.md): one command redraws the figures of the paper.
- [Command line](cli.md) (work in progress): `fgx plot` explains a bundled dataset or a CSV file without writing Python.
- [Web app](web-app.md): try fgx in the browser, with nothing to install.
- [API reference](api/index.md): every public class and function.
- [How fgx is built](https://jparisu.github.io/fgx/devs/): the developer pages, with the code structure, diagrams and examples.

## Paper

fgx implements the method of

> Javier Paris-Uhryn, Gonzalo Martínez-Muñoz and Carlos M. Alaíz.
> *Distribution-Aware Feature Response Explanations*. Manuscript submitted for publication.

!!! note "Paper link"
    Its link and full citation will be added here once the paper is public.
    Until then, cite it as above or use the repository's `CITATION.cff`.
