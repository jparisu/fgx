"""Configuration classes used by the coring module."""

from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    ContinuousFeatureConfiguration,
    FeatureConfiguration,
)

__all__ = [
    "CoreConfiguration",
    "BaseConfiguration",
    "RegressionBaseConfiguration",
    "ClassificationBaseConfiguration",
    "FeatureConfiguration",
    "ContinuousFeatureConfiguration",
    "CategoricalFeatureConfiguration",
]
