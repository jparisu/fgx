"""Probability distribution abstractions for :mod:`fgx.mathing`.

The module currently exposes the abstract :class:`Distribution` contract.
Concrete implementations live in submodules such as
:mod:`fgx.mathing.distributing.parametrizing`.
"""

from fgx.mathing.distributing.Distribution import Distribution

__all__ = ["Distribution"]
