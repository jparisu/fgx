"""fgx: distribution-aware feature response explanations for any model.

The most used classes and functions are available from the top-level package,
for example ``fgx.ExplanationGridPlot`` or ``fgx.set_seed``. They are imported
on first use, so ``import fgx`` stays fast. Every name is also importable from
its subpackage, which is where the API reference documents it.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from fgx._version import __version__

if TYPE_CHECKING:
    from fgx.coring import ExplanationConfiguration, ExplanationContext, FGXplanation
    from fgx.coring.configuring.basing import (
        ClassificationBaseConfiguration,
        RegressionBaseConfiguration,
    )
    from fgx.coring.configuring.featuring import (
        CategoricalFeatureConfiguration,
        NumericalFeatureConfiguration,
    )
    from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
    from fgx.datasetting import (
        BikeSharingDatasetAsset,
        ClassificationDatasetAsset,
        ClosedFormModelBuilder,
        DatasetPipeline,
        PenguinsDatasetAsset,
        RegressionDatasetAsset,
        SklearnModelBuilder,
        SyntheticClassificationDatasetAsset,
        SyntheticRegressionDatasetAsset,
        dataset_metadata,
        dataset_names,
        load_dataset,
    )
    from fgx.explaining import Canvas, ExplanationGridPlot
    from fgx.explaining.layering import (
        BandLayer,
        ClassDensityLayer,
        ClassDistributionLayer,
        ClassStackLayer,
        DistributionLayer,
        IceLayer,
        Layer,
        LayerRegistry,
        MeanLayer,
        PointsLayer,
    )
    from fgx.explaining.summarizing import ExplanationSummary, ExplanationSummary1D
    from fgx.mathing.localiting import ProductLocality, UniformLocality
    from fgx.mathing.localiting.kerneling import (
        Bandwidth,
        CategoricalKernel,
        CyclicKernel,
        EpanechnikovKernel,
        GaussianKernel,
        NormalizedGaussianKernel,
        TriangularKernel,
        UniformKernel,
    )
    from fgx.mathing.localiting.marginalizing import MarginalLocality
    from fgx.mathing.randoming import RandomGenerator, set_seed

# Public name -> module that defines it. Resolved lazily by ``__getattr__``.
_EXPORTS: dict[str, str] = {
    # Explanation pipeline
    "ExplanationConfiguration": "fgx.coring",
    "ExplanationContext": "fgx.coring",
    "FGXplanation": "fgx.coring",
    "RegressionBaseConfiguration": "fgx.coring.configuring.basing",
    "ClassificationBaseConfiguration": "fgx.coring.configuring.basing",
    "NumericalFeatureConfiguration": "fgx.coring.configuring.featuring",
    "CategoricalFeatureConfiguration": "fgx.coring.configuring.featuring",
    "LocalityConfiguration": "fgx.coring.configuring.localiting",
    "default_localities": "fgx.coring.configuring.localiting",
    # Plots and the statistics they draw
    "Canvas": "fgx.explaining",
    "ExplanationGridPlot": "fgx.explaining",
    "ExplanationSummary": "fgx.explaining.summarizing",
    "ExplanationSummary1D": "fgx.explaining.summarizing",
    # Layers: the pieces a Canvas draws, and the registry of their names
    "Layer": "fgx.explaining.layering",
    "LayerRegistry": "fgx.explaining.layering",
    "IceLayer": "fgx.explaining.layering",
    "MeanLayer": "fgx.explaining.layering",
    "BandLayer": "fgx.explaining.layering",
    "PointsLayer": "fgx.explaining.layering",
    "DistributionLayer": "fgx.explaining.layering",
    "ClassStackLayer": "fgx.explaining.layering",
    "ClassDensityLayer": "fgx.explaining.layering",
    "ClassDistributionLayer": "fgx.explaining.layering",
    # Localities and kernels
    "UniformLocality": "fgx.mathing.localiting",
    "ProductLocality": "fgx.mathing.localiting",
    "MarginalLocality": "fgx.mathing.localiting.marginalizing",
    "Bandwidth": "fgx.mathing.localiting.kerneling",
    "GaussianKernel": "fgx.mathing.localiting.kerneling",
    "NormalizedGaussianKernel": "fgx.mathing.localiting.kerneling",
    "EpanechnikovKernel": "fgx.mathing.localiting.kerneling",
    "TriangularKernel": "fgx.mathing.localiting.kerneling",
    "UniformKernel": "fgx.mathing.localiting.kerneling",
    "CyclicKernel": "fgx.mathing.localiting.kerneling",
    "CategoricalKernel": "fgx.mathing.localiting.kerneling",
    # Reproducibility
    "RandomGenerator": "fgx.mathing.randoming",
    "set_seed": "fgx.mathing.randoming",
    # Datasets and models
    "DatasetPipeline": "fgx.datasetting",
    "SklearnModelBuilder": "fgx.datasetting",
    "ClosedFormModelBuilder": "fgx.datasetting",
    "RegressionDatasetAsset": "fgx.datasetting",
    "ClassificationDatasetAsset": "fgx.datasetting",
    "BikeSharingDatasetAsset": "fgx.datasetting",
    "PenguinsDatasetAsset": "fgx.datasetting",
    "SyntheticRegressionDatasetAsset": "fgx.datasetting",
    "SyntheticClassificationDatasetAsset": "fgx.datasetting",
    "load_dataset": "fgx.datasetting",
    "dataset_names": "fgx.datasetting",
    "dataset_metadata": "fgx.datasetting",
}

__all__ = [
    "__version__",
    "ExplanationConfiguration",
    "ExplanationContext",
    "FGXplanation",
    "RegressionBaseConfiguration",
    "ClassificationBaseConfiguration",
    "NumericalFeatureConfiguration",
    "CategoricalFeatureConfiguration",
    "LocalityConfiguration",
    "default_localities",
    "Canvas",
    "ExplanationGridPlot",
    "ExplanationSummary",
    "ExplanationSummary1D",
    "Layer",
    "LayerRegistry",
    "IceLayer",
    "MeanLayer",
    "BandLayer",
    "PointsLayer",
    "DistributionLayer",
    "ClassStackLayer",
    "ClassDensityLayer",
    "ClassDistributionLayer",
    "UniformLocality",
    "ProductLocality",
    "MarginalLocality",
    "Bandwidth",
    "GaussianKernel",
    "NormalizedGaussianKernel",
    "EpanechnikovKernel",
    "TriangularKernel",
    "UniformKernel",
    "CyclicKernel",
    "CategoricalKernel",
    "RandomGenerator",
    "set_seed",
    "DatasetPipeline",
    "SklearnModelBuilder",
    "ClosedFormModelBuilder",
    "RegressionDatasetAsset",
    "ClassificationDatasetAsset",
    "BikeSharingDatasetAsset",
    "PenguinsDatasetAsset",
    "SyntheticRegressionDatasetAsset",
    "SyntheticClassificationDatasetAsset",
    "load_dataset",
    "dataset_names",
    "dataset_metadata",
]


def __getattr__(name: str) -> Any:
    """Import a public name from its subpackage on first access.

    Args:
        name: Attribute requested on the ``fgx`` package.

    Returns:
        The class or function exported under ``name``.

    Raises:
        AttributeError: If ``name`` is not a public name of ``fgx``.
    """
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'fgx' has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return the public names, including the lazily imported ones."""
    return sorted(set(globals()) | set(__all__))
