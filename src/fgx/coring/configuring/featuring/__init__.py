"""Feature configuration helpers for selecting studied features and values.

The :mod:`fgx.coring.configuring.featuring` package exposes the abstract
:class:`FeatureConfiguration` container together with categorical and numerical
specializations. The concrete classes provide ``from_default(...)`` helpers
that derive candidate feature values from a reference dataset, using unique
observed categories for categorical data and bin midpoints for numerical data.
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
