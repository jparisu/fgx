# Classification

A classifier returns one probability per class, \(\hat{f}_{c_k}(\mathbf{x})\), for \(k = 1, \dots, \kappa\).
fgx explains each class probability like a regression output, with the same weights for every class.
The per-class l-PDP is (paper Eq. (8))

\[
\text{l-PDP}_{\hat{f}_{c_k}}(\mathbf{x}_S) =
\frac{1}{\mathcal{K}_{\mathbf{x}_S}} \sum_{i=1}^{N}
\hat{f}_{c_k}(\mathbf{x}_S, \mathbf{x}_C^{(i)})\, K_{\mathbf{H}}(\mathbf{x}_S, \mathbf{x}_S^{(i)}).
\]

The probabilities of every row sum to one, so the per-class curves also sum to one at every \(\mathbf{x}_S\).
That is why fgx draws them as stacked areas.

## The model

Pass `predict_proba` (or any function that returns one column per class)
to a `ClassificationBaseConfiguration`.
`DatasetPipeline` does this for you on classification datasets.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from fgx.coring.configuring.basing import ClassificationBaseConfiguration

rng = np.random.default_rng(0)
data = pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200)})
labels = np.where(data["x1"] > 0.0, "high", "low")
model = RandomForestClassifier(n_estimators=20, random_state=0).fit(data, labels)

print(ClassificationBaseConfiguration(model.predict_proba, data).classes())
# ['high', 'low']: taken from model.classes_
print(ClassificationBaseConfiguration(lambda X: model.predict_proba(X), data).classes())
# ['class_0', 'class_1']: a plain function has no classes_
names = ["high x1", "low x1"]
print(ClassificationBaseConfiguration(model.predict_proba, data, class_names=names).classes())
```

## Techniques for classifiers

| Name | Draws |
|------|-------|
| `PDP-class` | Stacked per-class PDP. Always one unit tall. |
| `l-PDP-class` | Stacked per-class l-PDP. By default the stack is scaled by the reliability, so it is shorter where little data supports it. |
| `class-dist` | Density of the feature among the rows predicted as each class, weighted by the class share. Text features get stacked bars. |
| `class-violin` | Per category of a categorical feature, one violin per class of the predicted probability of the rows in that category. |
| `class-box` | As `class-violin`, with box plots. |
| `raw` | The data points, colored by predicted class. |

For a categorical feature, `PDP-class` and `l-PDP-class` draw one violin per class and category instead of a stack.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

plot = ExplanationGridPlot(
    context,
    ["bill_length_mm", "flipper_length_mm", "island"],
    techniques=["class-dist", "PDP-class", "l-PDP-class"],
    legend_cell=(0, -1),   # one legend, in the top-right cell
    shared_y=False,
)
plot.save("penguins.png")
```

![Penguins: class densities, PDP-class and l-PDP-class for bill length, flipper length and island](../images/classification_penguins.png)

Read the bill-length column from top to bottom.
The first row shows that the penguins with short bills are Adelie.
PDP still gives Gentoo about 30 % at short bills,
because it gives a short bill to the Gentoo penguins of the data, which never have one.
l-PDP keeps the probabilities of real penguins, and its stack shrinks where few penguins are.

### Stack height and reliability

`l-PDP-class` multiplies the stack by the reliability \(\mathcal{K}_{\mathbf{x}_S} / \max \mathcal{K}\),
so its height shows where the data is.
The paper draws the stack one unit tall everywhere and shows the reliability in the distribution row.
Get that version with `scale_by_reliability=False`:

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

plot = ExplanationGridPlot(
    context,
    ["bill_length_mm", "flipper_length_mm"],
    techniques=[("l-PDP-class", {"scale_by_reliability": False})],
    distribution_reliability=True,
)
plot.save("penguins_unit_stack.png")
```

## One class at a time

`class_selector` picks the class that the line techniques (`PDP`, `m-PDP`, `l-PDP`, `l-PDP-std`, `all`, `raw`) draw.
The y axis is then the probability of that class.
By default it is the first class.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

plot = ExplanationGridPlot(
    context,
    ["bill_length_mm", "island"],
    techniques=["PDP", "l-PDP-std"],
    class_selector="Gentoo",
)
plot.save("gentoo.png")
```

The standard deviation band is \(\text{mean} \pm k\,\sigma\) and can leave the \([0, 1]\) range of a probability.

## Binary problems

With two classes, the standard deviation of one class equals that of the other,
so one band describes both.
`show_boundary_std` draws it on the stack, as dashed lines around the boundary between the two areas:

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, SyntheticClassificationDatasetAsset
from fgx.explaining import ExplanationGridPlot

asset = SyntheticClassificationDatasetAsset("correlation", rng=0)
pipeline = DatasetPipeline(asset, asset.model_builder()).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

plot = ExplanationGridPlot(
    context,
    "x1",
    techniques=["raw", "PDP-class", ("l-PDP-class", {"show_boundary_std": True})],
)
plot.save("binary.png")
```

The model here is the paper's toy classifier \(g_c(x_1, x_2) = s(\sin(x_1) + x_2)\),
with \(s\) the sigmoid (paper Eq. (9)).
With more than two classes, each boundary gets the weighted standard deviation of the
cumulative probability of the classes below it.

## Categorical features

For a categorical feature, these techniques draw one violin (or box) per category and class:

- `PDP-class` sets every row to each category in turn and shows the spread of the predicted probabilities.
- `l-PDP-class` shows the predicted probabilities of the rows that belong to each category.
- `("l-PDP-class", {"categorical_weighted": True})` sets every row to each category, as PDP does,
  and weights it with the Aitchison-Aitken kernel: \(1 - \lambda\) for rows of that category,
  \(\lambda / (\gamma - 1)\) for the others.
  It is the only one of these views that `categorical_smoothing` changes.
- `class-violin` and `class-box` draw the same data as `l-PDP-class`:
  the predicted probabilities of the rows in each category.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))

plot = ExplanationGridPlot(
    context,
    "island",
    techniques=["PDP-class", ("l-PDP-class", {"categorical_weighted": True})],
    categorical_smoothing=1 / 6,   # the paper's value for island
)
plot.save("island.png")
```
