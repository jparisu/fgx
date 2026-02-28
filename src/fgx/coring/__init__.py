"""Core explainability contexts and configuration helpers."""

from fgx.coring.configuring import (
    BaseConfiguration,
    CategoricalFeatureConfiguration,
    ClassificationBaseConfiguration,
    ContinuousFeatureConfiguration,
    CoreConfiguration,
    FeatureConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.ExplainerContext import ExplainerContext
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.locality import LocalityContext
from fgx.coring.predicting import PredictionsContext

__all__ = [
    "ExplainerContext",
    "FGXplanation",
    "CoreConfiguration",
    "BaseConfiguration",
    "RegressionBaseConfiguration",
    "ClassificationBaseConfiguration",
    "FeatureConfiguration",
    "ContinuousFeatureConfiguration",
    "CategoricalFeatureConfiguration",
    "PredictionsContext",
    "LocalityContext",
]
