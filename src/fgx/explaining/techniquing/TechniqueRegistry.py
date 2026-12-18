"""Extensible registry of named explanation-plot techniques."""

from __future__ import annotations

from fgx.explaining.techniquing.ClassDensityTechnique import ClassDensityTechnique
from fgx.explaining.techniquing.ClassDistributionTechnique import ClassDistributionTechnique
from fgx.explaining.techniquing.ComparisonTechnique import ComparisonTechnique
from fgx.explaining.techniquing.LocalPDPTechnique import LocalPDPTechnique
from fgx.explaining.techniquing.LocalStdTechnique import LocalStdTechnique
from fgx.explaining.techniquing.MarginalPDPTechnique import MarginalPDPTechnique
from fgx.explaining.techniquing.PDPTechnique import PDPTechnique
from fgx.explaining.techniquing.RawDataTechnique import RawDataTechnique
from fgx.explaining.techniquing.StackedClassificationTechnique import (
    StackedClassificationTechnique,
)
from fgx.explaining.techniquing.Technique import Technique
from fgx.utilizing.structuring import GenericRegistry


def build_default_registry() -> GenericRegistry[Technique]:
    """Return a fresh registry populated with the built-in techniques."""
    registry: GenericRegistry[Technique] = GenericRegistry(Technique)  # type: ignore[type-abstract]
    registry.register("PDP", PDPTechnique(), aliases=["pdp"])
    registry.register("l-PDP", LocalPDPTechnique(), aliases=["lpdp", "l_pdp", "local-pdp"])
    registry.register("l-PDP-std", LocalStdTechnique(), aliases=["lpdp-std", "l-PDP-band"])
    registry.register("m-PDP", MarginalPDPTechnique(), aliases=["mpdp", "m_pdp", "marginal-pdp"])
    registry.register("all", ComparisonTechnique(), aliases=["comparison"])
    registry.register("raw", RawDataTechnique(), aliases=["raw-data", "scatter"])
    registry.register("class-dist", ClassDensityTechnique(), aliases=["class-density"])
    registry.register(
        "class-violin",
        ClassDistributionTechnique(kind="violin"),
        aliases=["class-dist-violin"],
    )
    registry.register(
        "class-box", ClassDistributionTechnique(kind="box"), aliases=["class-dist-box"]
    )
    registry.register(
        "PDP-class",
        StackedClassificationTechnique(
            "uniform", scale_by_reliability=False, categorical_kind="violin"
        ),
        aliases=["pdp-class"],
    )
    registry.register(
        "l-PDP-class",
        # Paper Eq. (8): the per-class l-PDP curves stack to 1; categorical
        # violins are weighted by the Aitchison-Aitken kernel (paper Eq. (10)).
        StackedClassificationTechnique(
            "kernel",
            scale_by_reliability=False,
            categorical_kind="violin",
            categorical_weighted=True,
        ),
        aliases=["lpdp-class"],
    )
    return registry


# Module-level, extensible registry used by the facade by default. Users may
# register custom techniques on it or pass their own registry.
TechniqueRegistry: GenericRegistry[Technique] = build_default_registry()
