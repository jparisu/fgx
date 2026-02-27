"""Locality functions and marginal partitioning helpers."""

from fgx.mathing.localiting.locality import (
    CategoricalLocality,
    DeltaLocality,
    KernelLocality,
    Locality,
    MarginalLocality,
    MultidimensionalLocality,
    NonLocality,
    UniformLocality,
)
from fgx.mathing.localiting.MarginalDivision import MarginalDivision

__all__ = [
    "CategoricalLocality",
    "DeltaLocality",
    "KernelLocality",
    "Locality",
    "MarginalDivision",
    "MarginalLocality",
    "MultidimensionalLocality",
    "NonLocality",
    "UniformLocality",
]
