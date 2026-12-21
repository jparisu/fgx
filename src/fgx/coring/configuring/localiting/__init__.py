"""Localities of an explanation: how close two points of the studied features are.

The :mod:`fgx.coring.configuring.localiting` package exposes
:class:`LocalityConfiguration`, one locality and the studied features it
compares, with class methods that build the usual ones (uniform, marginal
bins, the l-PDP kernel, a covariance kernel, products), and
:func:`default_localities`, the three localities an explanation gets by
default.
"""

from fgx.coring.configuring.localiting.default_localities import default_localities
from fgx.coring.configuring.localiting.LocalityConfiguration import LocalityConfiguration

__all__ = ["LocalityConfiguration", "default_localities"]
