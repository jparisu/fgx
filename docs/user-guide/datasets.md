# Datasets and models

`fgx.datasetting` ships the datasets of the paper, generates its synthetic data,
and fits scikit-learn models with one line.
None of it is needed to explain your own model:
see [Quickstart](../quickstart.md#your-own-model-and-dataframe).

## The catalog

Every dataset has a name. List them, load one by name, and read its credits:

```python
import fgx

print(fgx.dataset_names())
# ('bike_sharing', 'penguins', 'synthetic_regression', 'synthetic_classification',
#  'toy_regression', 'toy_classification', 'iris', 'wine', 'breast_cancer', 'diabetes')

asset = fgx.load_dataset("synthetic_regression", scenario="correlation", rng=0)
print(asset.problem_type(), asset.columns(), asset.target_column())
# regression ['x1', 'x2'] y

print(fgx.dataset_metadata("penguins").credit())
```

| Name | Task | Rows | Features | Origin |
|------|------|------|----------|--------|
| `bike_sharing` | regression | 728 | 12 | bundled CSV file |
| `penguins` | classification | 342 | 5 | bundled CSV file |
| `synthetic_regression` | regression | 500 | 2 | generated, paper Section 2 |
| `synthetic_classification` | classification | 500 | 2 | generated, paper Section 3 |
| `toy_regression`, `toy_classification` | both | 120 | 3 | generated |
| `iris`, `wine`, `breast_cancer` | classification | 150, 178, 569 | 4, 13, 30 | the copy installed with scikit-learn |
| `diabetes` | regression | 442 | 10 | the copy installed with scikit-learn |

Nothing is downloaded.
Each name maps to a class, such as `BikeSharingDatasetAsset` or `PenguinsDatasetAsset`;
`load_dataset(name, **kwargs)` passes its keyword arguments to the class.

### Bike sharing

Daily rentals of the Washington D.C. bike-sharing system in 2011 and 2012.
The target is `cnt`, the number of rentals.
The 12 features are `season`, `yr`, `mnth`, `holiday`, `weekday`, `workday`, `weather`,
`temp`, `atemp`, `hum`, `windspeed` and `days_since_2011`.
`temp` is in degrees Celsius, but `atemp`, the felt temperature, is not: it is the UCI value `a` rescaled as `34 a + 16`.
`mnth` (1 to 12) and `weekday` (0 = Sunday to 6) are declared cyclic,
and `season`, `holiday`, `workday` and `weather` hold text.
Columns that leak the target (`casual`, `registered`, `cnt_2d_bfr`) are dropped;
`BikeSharingDatasetAsset(raw=True)` keeps every column of the file.
`features=[...]` keeps a subset, for example the 11 of Molnar's book, without `atemp`
(a near copy of `temp`, with correlation 0.99).

### Penguins

Body measurements of 342 penguins of three species.
The target is `species`; the features are `island` (text), `bill_length_mm`,
`bill_depth_mm`, `flipper_length_mm` and `body_mass_g`.

### Synthetic datasets of the paper

`x1` and `x2` take values in \([-\pi, \pi]\), drawn in one of four scenarios:

| Scenario | \(x_1\) | \(x_2\) |
|----------|---------|---------|
| `uniform` | \(\mathcal{U}(-\pi, \pi)\) | \(\mathcal{U}(-\pi, \pi)\) |
| `non_uniform_x2` | \(\mathcal{U}(-\pi, \pi)\) | normal with \(\sigma = 2\pi/5\), truncated to \([-\pi, \pi]\) |
| `non_uniform_x1` | normal with \(\sigma = 2\pi/5\), truncated | \(\mathcal{U}(-\pi, \pi)\) |
| `correlation` | \(\mathcal{U}(-\pi, \pi)\) | uniform within \(\pi/2\) of \(x_1\), cut at \(\pm\pi\) |

Truncated draws are redrawn, never clipped.
The regression target is \(g(x_1, x_2) = \sin(x_1) + x_2\) (paper Eq. (4)).
The classification label is \(1\) when \(g > 0\), and the model is \(g_c = s(g)\), with \(s\) the sigmoid (paper Eq. (9)).
Both models are exact functions, so there is nothing to train:
`asset.model_builder()` returns them, ready for `DatasetPipeline`.

```python
import fgx

asset = fgx.SyntheticRegressionDatasetAsset("non_uniform_x1", n=500, sigma=1.0, rng=0)
pipeline = fgx.DatasetPipeline(asset, asset.model_builder()).fit()
base = pipeline.base_configuration()  # g(x1, x2) on the 500 generated rows
```

`sigma`, `half_width` (the \(\pi/2\) of `correlation`) and `n` change the scenario.
The functions behind them are in `fgx.datasetting.synthetic_scenarios`.
The paper's figures draw the four scenarios one after another from one generator;
the [paper notebook](../paper.md) sets the seed, `n` and `sigma` of each.

### Your own data

Wrap a DataFrame and a target in a `DatasetAsset` to use the pipeline with it:

```python
import pandas as pd

import fgx
from fgx.datasetting import DatasetAsset

frame = pd.DataFrame(
    {
        "size": [50, 70, 90, 120, 65, 80, 100, 55],
        "district": ["A", "B", "A", "B", "C", "C", "A", "B"],
        "price": [150, 210, 260, 330, 190, 240, 300, 160],
    }
)
asset = DatasetAsset(
    frame.drop(columns="price"),
    frame["price"],
    problem="regression",
    target_name="price",
    dataset_name="flats",
)
builder = fgx.SklearnModelBuilder.from_preset("linear", "regression")
pipeline = fgx.DatasetPipeline(asset, builder, test_size=0.25, rng=0).fit()
print(asset.metadata().categorical_features)  # ('district',)
```

## The pipeline

[`DatasetPipeline`][fgx.datasetting.DatasetPipeline.DatasetPipeline] prepares the data,
fits the model and hands both to `fgx.coring`. `fit()` runs these steps:

1. Drop the rows with a missing target.
2. Handle missing feature values (infinite values count as missing): `missing="drop"` (default)
   drops the rows, `missing="impute"` fills numbers with the training median and categories with
   the most frequent value.
3. Split off `test_size` of the rows (none by default), stratified by class for classifiers when
   possible. When a class has a single row, or a part has fewer rows than classes, the split is
   random and a warning says so.
4. Fit the model on the training rows. Text columns are one-hot encoded inside the model,
   so the explained model still takes the raw columns.
5. Score the model on the test rows: R² for regression, accuracy for classification.

| Method | Returns |
|--------|---------|
| `base_configuration(split=None)` | The model and the rows to explain: `"test"` (the default when there is a test part), `"train"` or `"all"`. |
| `test_score()` | The score of step 5, or `None` without a test part. |
| `train_features()`, `train_target()`, `test_features()`, `test_target()` | The prepared data. |
| `fitted_model()` | The fitted estimator (a scikit-learn pipeline when it encodes or scales). |

The paper explains models on held-out data, which is what `base_configuration()` returns by default.

## Models

`SklearnModelBuilder.from_preset(preset, problem_type)` builds a scikit-learn model with sensible defaults:

| Preset | Regression | Classification | Scales numbers |
|--------|------------|----------------|----------------|
| `random_forest` | `RandomForestRegressor` | `RandomForestClassifier` | no |
| `gradient_boosting` | `GradientBoostingRegressor` | `GradientBoostingClassifier` | no |
| `knn` | `KNeighborsRegressor` | `KNeighborsClassifier` | yes |
| `mlp` | `MLPRegressor` | `MLPClassifier` | yes |
| `linear` | `Ridge` | `LogisticRegression` | yes |

Keyword arguments override the estimator defaults,
and `rng` seeds the estimator's `random_state`:

```python
import fgx
from fgx.datasetting.modeling import default_hyperparameters

print(default_hyperparameters("random_forest", "regression"))  # {'n_estimators': 100}
builder = fgx.SklearnModelBuilder.from_preset(
    "random_forest", "regression", rng=0, n_estimators=50, max_depth=10
)
```

`search` picks hyperparameters by a shuffled `cv`-fold cross-validated grid search on the training rows
(stratified for classifiers), and refits the best model on all of them.
`best_params()` and `cv_score()` report the choice and its mean score (R² or accuracy, or `scoring`):

```python
import fgx

builder = fgx.SklearnModelBuilder.from_preset(
    "random_forest", "regression", search={"max_depth": [4, 8, None]}, cv=5, rng=0
)
pipeline = fgx.DatasetPipeline(fgx.BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
print(builder.best_params(), round(builder.cv_score(), 2), round(pipeline.test_score(), 2))
# {'max_depth': None} 0.87 0.87
```

Text columns are one-hot encoded by default. `categorical_encoding="ordinal"` gives each category an
integer code instead, which suits tree models; `category_order` sets the order of the codes.
`categorical_encoding="native"` gives the categories to the estimator as they are,
for estimators that split on categories themselves (the scikit-learn random forests;
their classifiers only for two classes):

```python
import fgx

builder = fgx.SklearnModelBuilder.from_preset(
    "random_forest",
    "regression",
    rng=0,
    categorical_encoding="ordinal",
    category_order={"weather": ["GOOD", "MISTY", "BAD"]},
)
```

Any other estimator works through `SklearnModelBuilder(estimator)`,
and any Python function through `ClosedFormModelBuilder(function)`:

```python
from sklearn.svm import SVR

import fgx

svr = fgx.SklearnModelBuilder(SVR(C=10.0), scale_numeric=True)
doubled = fgx.ClosedFormModelBuilder(lambda X: 2.0 * X["x1"].to_numpy())
```

## Credits and licenses

--8<-- "DATASETS.md:3"
