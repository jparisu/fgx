"""Feature configuration helpers for selecting studied features and values.

The :mod:`fgx.coring.configuring.featuring` package exposes the abstract
:class:`FeatureConfiguration` container together with categorical and numerical
specializations. The concrete classes provide ``from_default(...)`` helpers
that derive candidate feature values from a reference dataset: the unique
observed categories for categorical data and ``100`` evenly spaced values over
the observed range for numerical data. How close two values are is set apart,
by the localities (:mod:`fgx.coring.configuring.localiting`).
"""

from fgx.coring.configuring.featuring.CategoricalFeatureConfiguration import (
    CategoricalFeatureConfiguration,
)
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.coring.configuring.featuring.NumericalFeatureConfiguration import (
    NumericalFeatureConfiguration,
)

__all__ = [
    "FeatureConfiguration",
    "CategoricalFeatureConfiguration",
    "NumericalFeatureConfiguration",
]
