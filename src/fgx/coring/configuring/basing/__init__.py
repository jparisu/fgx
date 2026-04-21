"""Base configuration classes for model-and-dataset explanation setup.

The :mod:`fgx.coring.configuring.basing` package exposes shared configuration
primitives used to pair a reference dataset with a prediction callable.
Classification configurations can infer class names from the model output
shape, while regression configurations always expose a single ``"target"``
output.
"""

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.basing.ClassificationBaseConfiguration import (
    ClassificationBaseConfiguration,
)
from fgx.coring.configuring.basing.RegressionBaseConfiguration import (
    RegressionBaseConfiguration,
)

__all__ = [
    "BaseConfiguration",
    "ClassificationBaseConfiguration",
    "RegressionBaseConfiguration",
]
