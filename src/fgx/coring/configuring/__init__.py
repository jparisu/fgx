"""Configuration helpers for preparing models and datasets for explanations.

The :mod:`fgx.coring.configuring` package exposes
:class:`ConfigurationContext`, which combines a base model-and-dataset
configuration with per-feature candidate values to build the virtual dataset,
its corresponding grid, and grid-aligned predictions.
"""

from fgx.coring.configuring.ConfigurationContext import ConfigurationContext

__all__ = ["ConfigurationContext"]
