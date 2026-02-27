# Resourcing: Modeling

## `fgx.resourcing.modeling.DummyRegressionModel.DummyRegressionModel`

- Arguments: `model_prediction: Callable[[pd.DataFrame], np.ndarray]`
- Returns: instance with `predict(x)`
- Behavior: wraps a custom prediction callable in a scikit-learn-like API.

::: fgx.resourcing.modeling.DummyRegressionModel.DummyRegressionModel

## `fgx.resourcing.modeling.DummyClassificationModel.DummyClassificationModel`

- Arguments: `model_prediction_proba`, optional `classes`
- Returns: instance with `predict_proba(x)` and `predict(x)`
- Behavior: wraps custom probabilistic predictions in a classifier interface.

::: fgx.resourcing.modeling.DummyClassificationModel.DummyClassificationModel
