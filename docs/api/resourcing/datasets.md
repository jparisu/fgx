# Resourcing: Datasets

## Regression

### `fgx.resourcing.dataseting.regression.toy_regression_dataset.toy_regression_dataset`

- Arguments: `n_samples`, `x1_limits`, `x2_limits`, `y_limits`, `rng`, `uniformity_x1`, `uniformity_x2`, `correlation`, `target_function`
- Returns: `(X: pd.DataFrame, y: pd.Series)`
- Behavior: generates a configurable synthetic regression dataset.

::: fgx.resourcing.dataseting.regression.toy_regression_dataset.toy_regression_dataset

### `fgx.resourcing.dataseting.regression.bikes.bikes`

- Arguments: optional `use_columns`
- Returns: `(X, y)`
- Behavior: loads and preprocesses bike-sharing demand data.

::: fgx.resourcing.dataseting.regression.bikes.bikes

### `fgx.resourcing.dataseting.regression.california_housing.california_housing`

- Arguments: optional `use_columns`
- Returns: `(X, y)`
- Behavior: loads California housing data.

::: fgx.resourcing.dataseting.regression.california_housing.california_housing

### `fgx.resourcing.dataseting.regression.diabetes.diabetes`

- Arguments: optional `use_columns`
- Returns: `(X, y)`
- Behavior: loads diabetes progression data.

::: fgx.resourcing.dataseting.regression.diabetes.diabetes

### `fgx.resourcing.dataseting.regression.wine_quality_red.wine_quality_red`

- Arguments: optional `use_columns`
- Returns: `(X, y)`
- Behavior: loads red wine quality data.

::: fgx.resourcing.dataseting.regression.wine_quality_red.wine_quality_red

### `fgx.resourcing.dataseting.regression.auto_mpg.auto_mpg`

- Arguments: optional `use_columns`
- Returns: `(X, y)`
- Behavior: loads and cleans Auto MPG data.

::: fgx.resourcing.dataseting.regression.auto_mpg.auto_mpg

## Classification

### `fgx.resourcing.dataseting.classification.toy_classification_dataset.toy_classification_dataset`

- Arguments: same synthetic controls as toy regression, plus `threshold_proportion`
- Returns: `(X: pd.DataFrame, y: pd.Series)`
- Behavior: converts toy regression output into binary labels.

::: fgx.resourcing.dataseting.classification.toy_classification_dataset.toy_classification_dataset

### `fgx.resourcing.dataseting.classification.iris.iris`

- Arguments: optional `use_columns`
- Returns: `(X, y)`
- Behavior: loads iris data with species labels.

::: fgx.resourcing.dataseting.classification.iris.iris

### `fgx.resourcing.dataseting.classification.penguins.penguins`

- Arguments: optional `use_columns`
- Returns: `(X, y)`
- Behavior: loads Palmer Penguins data.

::: fgx.resourcing.dataseting.classification.penguins.penguins

### `fgx.resourcing.dataseting.classification.breast_cancer.breast_cancer`

- Arguments: optional `use_columns`
- Returns: `(X, y)`
- Behavior: loads breast cancer data with string labels.

::: fgx.resourcing.dataseting.classification.breast_cancer.breast_cancer
