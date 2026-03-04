"""Utility subpackage for reusable helpers and structural abstractions."""

from fgx.utilizing.colors import Color
from fgx.utilizing.exceptions import ThisShouldNotHappen
from fgx.utilizing.names import Naming_convention, naming_convention
from fgx.utilizing.types import is_hashable

__all__ = [
    "Color",
    "ThisShouldNotHappen",
    "Naming_convention",
    "is_hashable",
    "naming_convention",
]
