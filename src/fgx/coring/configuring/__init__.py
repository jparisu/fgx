"""Configuration of an explanation: model and data, studied features and localities.

The :mod:`fgx.coring.configuring` package exposes
:class:`ExplanationConfiguration`, which combines a base model-and-dataset
configuration (:mod:`~fgx.coring.configuring.basing`), the studied features and
their candidate values (:mod:`~fgx.coring.configuring.featuring`) and the
localities (:mod:`~fgx.coring.configuring.localiting`). It builds the virtual
dataset, its grid and the grid-aligned predictions.
"""

from fgx.coring.configuring.ExplanationConfiguration import ExplanationConfiguration

__all__ = ["ExplanationConfiguration"]
