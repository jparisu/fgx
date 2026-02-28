"""Feature configuration classes for coring."""

from fgx.coring.configuring.featuring.CategoricalFeatureConfiguration import CategoricalFeatureConfiguration
from fgx.coring.configuring.featuring.ContinuousFeatureConfiguration import ContinuousFeatureConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration

__all__ = ["FeatureConfiguration", "ContinuousFeatureConfiguration", "CategoricalFeatureConfiguration"]
