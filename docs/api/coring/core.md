# Coring: Core

## `fgx.coring`

- Arguments: N/A
- Returns: module-level API exports
- Behavior: exposes explainability contexts, result containers, and configuration classes.

::: fgx.coring

## `fgx.coring.ExplanationContext`

- Arguments: `configuration`, optional `predictions_context`, optional `locality_context`, optional `default_locality_configurations`
- Returns: composed explainability context
- Behavior: combines prediction grades and locality techniques and returns `FGXplanation` objects.

::: fgx.coring.ExplanationContext.ExplanationContext

## `fgx.coring.FGXplanation`

- Arguments: `outputs`, optional `grade`, optional `locality_weights`, optional `locality_technique`
- Returns: explanation result container
- Behavior: stores output-stacked hyperplanes and optional locality weights, with getters for outputs/samples and averaging methods.

::: fgx.coring.FGXplanation.FGXplanation

## `fgx.coring.predicting.PredictionsContext`

- Arguments: `configuration`
- Returns: prediction context
- Behavior: returns cached predictions by grade (`grade=0` raw model predictions, `grade>=1` numeric derivative grades), and wraps them as `FGXplanation`.

::: fgx.coring.predicting.PredictionsContext.PredictionsContext

## `fgx.coring.locality.LocalityContext`

- Arguments: `configuration`, optional `register_default_localities`
- Returns: locality context
- Behavior: registers locality techniques, auto-adds defaults (`__uniform__`, `__marginal__`, `__kernel__`), and caches locality weights on the study grid.

::: fgx.coring.locality.LocalityContext.LocalityContext

## `fgx.coring.locality.LocalityRegistry`

- Arguments: N/A
- Returns: alias-aware locality registry
- Behavior: stores locality instances and resolves names/aliases preserving reserved-name underscores.

::: fgx.coring.locality.LocalityContext.LocalityRegistry

## `fgx.coring.locality.locality_utils`

- `generate_uniform_locality`: build uniform locality.
- `generate_marginal_locality`: build marginal locality based on configuration and data.
- `generate_kernel_locality`: build kernel locality based on configuration and data.
- `default_localities`: create built-in `__uniform__`, `__marginal__`, `__kernel__`.
- `reckon_locality_weights`: compute sample-by-grid locality weights.
- `is_default_locality_name`: validate reserved locality name.
- `default_locality_aliases`: provide plain aliases (`uniform`, `marginal`, `kernel`).

::: fgx.coring.locality.locality_utils.generate_uniform_locality
::: fgx.coring.locality.locality_utils.generate_marginal_locality
::: fgx.coring.locality.locality_utils.generate_kernel_locality
::: fgx.coring.locality.locality_utils.default_localities
::: fgx.coring.locality.locality_utils.reckon_locality_weights
::: fgx.coring.locality.locality_utils.is_default_locality_name
::: fgx.coring.locality.locality_utils.default_locality_aliases

## `fgx.coring.configuring.CoreConfiguration`

- Arguments: `base`, `study_features`
- Returns: core configuration
- Behavior: builds cached grid/dataframe/prediction structures consumed by coring contexts.

::: fgx.coring.configuring.CoreConfiguration.CoreConfiguration

## `fgx.coring.configuring.basing`

- `BaseConfiguration`: abstract model/dataset contract.
- `RegressionBaseConfiguration`: single-output regression wrapper.
- `ClassificationBaseConfiguration`: multi-class probability wrapper.

::: fgx.coring.configuring.basing.BaseConfiguration.BaseConfiguration
::: fgx.coring.configuring.basing.RegressionBaseConfiguration.RegressionBaseConfiguration
::: fgx.coring.configuring.basing.ClassificationBaseConfiguration.ClassificationBaseConfiguration

## `fgx.coring.configuring.featuring`

- `FeatureConfiguration`: abstract feature-study contract.
- `ContinuousFeatureConfiguration`: numeric grid feature configuration.
- `CategoricalFeatureConfiguration`: categorical feature configuration.

::: fgx.coring.configuring.featuring.FeatureConfiguration.FeatureConfiguration
::: fgx.coring.configuring.featuring.ContinuousFeatureConfiguration.ContinuousFeatureConfiguration
::: fgx.coring.configuring.featuring.CategoricalFeatureConfiguration.CategoricalFeatureConfiguration
