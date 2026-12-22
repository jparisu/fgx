"""Extensible registry of the standard layer names."""

from __future__ import annotations

from fgx.explaining.layering.BandLayer import BandLayer
from fgx.explaining.layering.ClassDensityLayer import ClassDensityLayer
from fgx.explaining.layering.ClassDistributionLayer import ClassDistributionLayer
from fgx.explaining.layering.ClassStackLayer import ClassStackLayer
from fgx.explaining.layering.DistributionLayer import DistributionLayer
from fgx.explaining.layering.IceLayer import IceLayer
from fgx.explaining.layering.Layer import Layer
from fgx.explaining.layering.MeanLayer import MeanLayer
from fgx.explaining.layering.PointsLayer import PointsLayer
from fgx.utilizing.structuring import GenericRegistry


def build_default_registry() -> GenericRegistry[Layer]:
    """Return a fresh registry with the standard layer names.

    ``PDP`` / ``m-PDP`` / ``l-PDP`` are the mean of the ``uniform`` /
    ``marginal`` / ``kernel`` locality, ``ICE`` / ``m-ICE`` / ``l-ICE`` their
    ICE curves and ``PDP-std`` / ``m-PDP-std`` / ``l-PDP-std`` their spread
    bands. ``raw`` is the prediction of every row, ``PDP-class`` /
    ``l-PDP-class`` the stacked class probabilities, ``class-dist`` the
    feature density per class, ``class-violin`` / ``class-box`` the class
    probabilities per category, and ``distribution`` the feature histogram.

    Returns:
        The registry; register more layers on it, or pass it to a figure.
    """
    registry: GenericRegistry[Layer] = GenericRegistry(Layer)  # type: ignore[type-abstract]
    registry.register("PDP", MeanLayer("uniform"), aliases=["pdp"])
    registry.register("m-PDP", MeanLayer("marginal"), aliases=["mpdp", "m_pdp", "marginal-pdp"])
    registry.register("l-PDP", MeanLayer("kernel"), aliases=["lpdp", "l_pdp", "local-pdp"])
    registry.register("ICE", IceLayer("uniform"), aliases=["ice"])
    registry.register("m-ICE", IceLayer("marginal"), aliases=["mice", "m_ice", "marginal-ice"])
    registry.register("l-ICE", IceLayer("kernel"), aliases=["lice", "l_ice", "local-ice"])
    registry.register("PDP-std", BandLayer("uniform"), aliases=["pdp-std", "PDP-band"])
    registry.register("m-PDP-std", BandLayer("marginal"), aliases=["mpdp-std", "m-PDP-band"])
    registry.register("l-PDP-std", BandLayer("kernel"), aliases=["lpdp-std", "l-PDP-band"])
    registry.register("raw", PointsLayer(), aliases=["raw-data", "scatter"])
    registry.register("PDP-class", ClassStackLayer("uniform"), aliases=["pdp-class"])
    # Paper Eq. (8): the per-class l-PDP curves stack to 1; categorical violins
    # are weighted by the Aitchison-Aitken kernel (paper Eq. (10)).
    registry.register("l-PDP-class", ClassStackLayer("kernel"), aliases=["lpdp-class"])
    registry.register("class-dist", ClassDensityLayer(), aliases=["class-density"])
    registry.register(
        "class-violin", ClassDistributionLayer({"kind": "violin"}), aliases=["class-dist-violin"]
    )
    registry.register(
        "class-box", ClassDistributionLayer({"kind": "box"}), aliases=["class-dist-box"]
    )
    registry.register("distribution", DistributionLayer(), aliases=["feature-distribution"])
    return registry


LayerRegistry: GenericRegistry[Layer] = build_default_registry()
"""The registry of standard layer names that figures use by default.

Register custom layers on it, or give a figure a registry of your own.
"""
