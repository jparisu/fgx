# fgx.coring

Turns a model and a dataset into explanations.
An [`ExplanationConfiguration`][fgx.coring.configuring.ExplanationConfiguration.ExplanationConfiguration]
holds the model and data, the studied features and the localities, and builds the virtual dataset of ICE points;
an [`ExplanationContext`][fgx.coring.ExplanationContext.ExplanationContext]
predicts it once and pairs it with the weights of each locality;
and an [`ExplanationSummary`][fgx.coring.summarizing.ExplanationSummary.ExplanationSummary]
reduces the result to curves and bands.

```python
from fgx.coring import ExplanationContext, FGXplanation
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
from fgx.coring.summarizing import ExplanationSummary
```

## Explanations

::: fgx.coring.ExplanationContext.ExplanationContext

::: fgx.coring.FGXplanation.FGXplanation

## Configuration

::: fgx.coring.configuring.ExplanationConfiguration.ExplanationConfiguration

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

### Localities

::: fgx.coring.configuring.localiting.LocalityConfiguration.LocalityConfiguration
    options:
      heading_level: 4

::: fgx.coring.configuring.localiting.default_localities.default_localities
    options:
      heading_level: 4

## Summaries

::: fgx.coring.summarizing.ExplanationSummary.ExplanationSummary

::: fgx.coring.summarizing.Curve

::: fgx.coring.summarizing.ICEBundle

::: fgx.coring.summarizing.Band

::: fgx.coring.summarizing.FeatureKind
