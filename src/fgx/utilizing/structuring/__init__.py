"""Reusable structure abstractions and registry primitives."""

from fgx.utilizing.structuring.GenericEnumRegistry import GenericEnumRegistry
from fgx.utilizing.structuring.GenericFactory import Factory, GenericFactory
from fgx.utilizing.structuring.GenericParameter import GenericParameter
from fgx.utilizing.structuring.GenericRegistry import GenericRegistry
from fgx.utilizing.structuring.GenericSingleton import GenericSingleton

__all__ = [
    "Factory",
    "GenericEnumRegistry",
    "GenericFactory",
    "GenericParameter",
    "GenericRegistry",
    "GenericSingleton",
]
