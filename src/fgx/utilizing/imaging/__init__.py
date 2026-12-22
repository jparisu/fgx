"""Image post-processing utilities for :mod:`fgx.utilizing`.

These helpers rely on the optional ``Pillow`` dependency (the ``image`` extra).
Importing this package does not import Pillow; it is loaded lazily when a helper
is called, so environments without the extra can still import ``fgx``.
"""

from fgx.utilizing.imaging.trim_white_borders import trim_white_borders

__all__ = ["trim_white_borders"]
