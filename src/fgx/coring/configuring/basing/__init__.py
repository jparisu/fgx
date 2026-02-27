"""Base model/data configuration classes for coring."""

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.basing.ClassificationBaseConfiguration import ClassificationBaseConfiguration
from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration

__all__ = ["BaseConfiguration", "RegressionBaseConfiguration", "ClassificationBaseConfiguration"]
