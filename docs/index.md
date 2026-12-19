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

![PDP and l-PDP of a random forest on the bike-sharing data. PDP is flat over the months; l-PDP shows the winter drop.](images/index_bike_sharing.png)

*PDP (top) and l-PDP with one and two standard deviations (middle) of a random forest
trained on the bike-sharing data. The bottom row is the distribution of each feature,
with the normalization factor of l-PDP as a green curve.
Month is cyclic, so December and January are neighbors.*

The figure takes a few lines:

```python
import fgx

dataset = fgx.BikeSharingDatasetAsset()
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()

context = fgx.ExplanationContext(fgx.ConfigurationContext(pipeline.base_configuration()))
plot = fgx.ExplanationGridPlot(
    context,
    ["temp", "hum", "mnth"],
    techniques=["PDP", "l-PDP-std"],
    cyclic_features={"mnth": 12},
    distribution_reliability=True,
)
plot.save("bike_sharing.png")
```

## Where to go next

- [Installation](installation.md): install from GitHub, with optional extras.
- [Quickstart](quickstart.md): a regression and a classification example in ten lines each,
  and how to explain your own model.
- [User guide](user-guide/techniques.md): the techniques, feature types, kernels, classification and plotting options.
- [Method](method.md): the equations of the paper and the code that implements each one.
- [Reproducing the paper](paper.md): one command redraws the figures of the paper.
- [Command line](cli.md): `fgx plot` explains a bundled dataset or a CSV file without writing Python.
- [Web app](web-app.md): try fgx in the browser, with nothing to install.
- [API reference](api/index.md): every public class and function.

## Paper

fgx implements the method of

> Javier Paris-Uhryn, Gonzalo Martínez-Muñoz and Carlos M. Alaíz.
> *Distribution-Aware Feature Response Explanations*. Manuscript submitted for publication.

!!! note "Paper link"
    Its link and full citation will be added here once the paper is public.
    Until then, cite it as above or use the repository's `CITATION.cff`.
