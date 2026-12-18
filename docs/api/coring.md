# fgx.coring

Turns a model and a dataset into explanations.
A [`ConfigurationContext`][fgx.coring.configuring.ConfigurationContext.ConfigurationContext]
builds the virtual dataset of ICE points,
an [`ExplanationContext`][fgx.coring.ExplanationContext.ExplanationContext]
predicts it once and pairs it with locality weights,
and an [`ExplanationSummary`][fgx.coring.summarizing.ExplanationSummary.ExplanationSummary]
reduces the result to curves and bands.

```python
from fgx.coring import ExplanationContext, FGXplanation
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.summarizing import ExplanationSummary
```

## Explanation contexts

::: fgx.coring.ExplanationContext.ExplanationContext

::: fgx.coring.FGXplanation.FGXplanation

::: fgx.coring.LocalityContext.LocalityContext

::: fgx.coring.PredictionContext.PredictionContext

## Configuration

::: fgx.coring.configuring.ConfigurationContext.ConfigurationContext

### Model and dataset

::: fgx.coring.configuring.basing.BaseConfiguration.BaseConfiguration
    options:
      heading_level: 4

::: fgx.coring.configuring.basing.RegressionBaseConfiguration.RegressionBaseConfiguration
    options:
      heading_level: 4

::: fgx.coring.configuring.basing.ClassificationBaseConfiguration.ClassificationBaseConfiguration
    options:
      heading_level: 4

### Studied features

::: fgx.coring.configuring.featuring.FeatureConfiguration.FeatureConfiguration
    options:
      heading_level: 4

::: fgx.coring.configuring.featuring.NumericalFeatureConfiguration.NumericalFeatureConfiguration
    options:
      heading_level: 4

::: fgx.coring.configuring.featuring.CategoricalFeatureConfiguration.CategoricalFeatureConfiguration
    options:
      heading_level: 4

## Summaries

::: fgx.coring.summarizing.ExplanationSummary.ExplanationSummary

::: fgx.coring.summarizing.Curve

::: fgx.coring.summarizing.ICEBundle

::: fgx.coring.summarizing.Band

::: fgx.coring.summarizing.FeatureKind
