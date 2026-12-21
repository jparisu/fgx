"""High-level plotting of explanation techniques (domain + visualization)."""

from fgx.explaining.binding import (
    DatasetDimension,
    FeatureDimension,
    GridBinding,
    PlotDimension,
    TechniqueDimension,
)
from fgx.explaining.ExplanationGridPlot import ExplanationGridPlot
from fgx.explaining.FeatureDistributionBox import FeatureDistributionBox
from fgx.explaining.summarizing import ExplanationSummary, ExplanationSummary1D
from fgx.explaining.surfacing import (
    FeatureDistributionSurface,
    FeatureDistributionSurfacePlot,
)
from fgx.explaining.techniquing import (
    LocalPDPTechnique,
    MarginalPDPTechnique,
    PDPTechnique,
    RawDataTechnique,
    Technique,
    TechniqueRegistry,
    build_default_registry,
)

__all__ = [
    "DatasetDimension",
    "ExplanationGridPlot",
    "ExplanationSummary",
    "ExplanationSummary1D",
    "FeatureDimension",
    "FeatureDistributionBox",
    "FeatureDistributionSurface",
    "FeatureDistributionSurfacePlot",
    "GridBinding",
    "LocalPDPTechnique",
    "MarginalPDPTechnique",
    "PDPTechnique",
    "PlotDimension",
    "RawDataTechnique",
    "Technique",
    "TechniqueDimension",
    "TechniqueRegistry",
    "build_default_registry",
]
