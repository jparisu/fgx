# Quickstart

Three examples: a regression model, a classification model,
and your own model on your own DataFrame.
Each one ends with a PNG file in the working directory.

## Regression

Train a random forest on the bike-sharing data and explain three features.
`mnth` is the month (1 to 12), so it is declared cyclic with period 12:
December and January are then one month apart, not eleven.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))
plot = ExplanationGridPlot(context, ["temp", "hum", "mnth"], cyclic_features={"mnth": 12})
plot.save("bike_sharing.png")
```

![Default grid: PDP, l-PDP and m-PDP rows for temp, hum and mnth](images/quickstart_regression.png)

What each line does:

1. `from_preset` picks a scikit-learn `RandomForestRegressor`; `rng=0` fixes its seed.
2. `DatasetPipeline` holds out a third of the rows, fits the model on the rest
   and scores it (`pipeline.test_score()` is the R² on the held-out rows).
3. `base_configuration()` pairs the fitted model with the held-out rows.
   Those rows are the data the explanation averages over.
4. `ExplanationContext` holds the model and the data. The plot calls the model once
   per feature, on every ICE point, and all techniques reuse those predictions.
5. `ExplanationGridPlot` draws one column per feature and one row per technique.
   The default rows are PDP, l-PDP and m-PDP; the last row is the distribution of each feature.

The month column shows why l-PDP exists. PDP is almost flat: it averages over
every row, so each month is mixed with temperatures from the whole year.
l-PDP weights each row by how close its month is, and shows fewer rentals in winter.

## Classification

The penguins data has three species. `island` holds text,
so fgx treats it as a categorical feature without being told.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration()))
features = ["bill_length_mm", "flipper_length_mm", "island"]
plot = ExplanationGridPlot(context, features, techniques=["PDP-class", "l-PDP-class"])
plot.save("penguins.png")
```

![Stacked class probabilities with PDP and l-PDP, and violins for island](images/quickstart_classification.png)

Each numerical column stacks the probability of every class.
With PDP, Gentoo keeps a sizable probability for short bills;
with l-PDP it vanishes, because no short-billed penguin in the data is a Gentoo.
For `island`, each category gets one violin per class.
[Classification](user-guide/classification.md) explains every option.

## Your own model and DataFrame

Any fitted model works, as long as it accepts a DataFrame with the training columns
and returns a NumPy array.
Pass the prediction method and the data you want to explain to a base configuration:
`model.predict` with `RegressionBaseConfiguration`,
`model.predict_proba` with `ClassificationBaseConfiguration`.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.explaining import ExplanationGridPlot

rng = np.random.default_rng(0)
x1 = rng.uniform(-3.0, 3.0, 400)
x2 = x1 + rng.normal(0.0, 0.5, 400)  # x2 follows x1: the features are correlated
data = pd.DataFrame({"x1": x1, "x2": x2})
model = GradientBoostingRegressor(random_state=0).fit(data, np.sin(x1) + x2)

base = RegressionBaseConfiguration(model.predict, data)
context = ExplanationContext(ConfigurationContext(base))
ExplanationGridPlot(context, ["x1", "x2"]).save("my_model.png")
```

For a classifier, use `predict_proba`. The class names come from `model.classes_`:

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import ClassificationBaseConfiguration
from fgx.explaining import ExplanationGridPlot

rng = np.random.default_rng(0)
data = pd.DataFrame({"x1": rng.normal(size=300), "x2": rng.normal(size=300)})
labels = np.where(data["x1"] + data["x2"] > 0.0, "yes", "no")
model = LogisticRegression().fit(data, labels)

base = ClassificationBaseConfiguration(model.predict_proba, data)
print(base.classes())  # ['no', 'yes']
context = ExplanationContext(ConfigurationContext(base))
plot = ExplanationGridPlot(context, ["x1", "x2"], techniques=["PDP-class", "l-PDP-class"])
plot.save("my_classifier.png")
```

The model can be anything callable: a scikit-learn pipeline, a wrapper around a
PyTorch network, or a closed-form function such as `lambda X: 2.0 * X["x1"].to_numpy()`.
fgx only calls it on DataFrames with the same columns as `data`.

Next: [Techniques](user-guide/techniques.md) for what each row means,
or [Plotting](user-guide/plotting.md) to change the layout.
