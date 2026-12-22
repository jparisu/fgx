"""Data of the interactive figure of ``fgx.mathing.localiting``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.mathing.localiting import DeltaLocality, Locality, UniformLocality, silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality
from fgx.mathing.randoming import RandomGenerator

REFERENCES = [2.5, 5.0, 8.0]
X = np.round(np.linspace(0.0, 10.0, 201), 4)  # holds every reference, so delta shows


def weights() -> dict[str, Any]:
    """The weight of every value of a feature around a reference value, for four localities."""
    data = np.clip(RandomGenerator(0).normal(5.0, 2.0, 80), 0.0, 10.0)
    column = data.reshape(-1, 1)
    localities: dict[str, tuple[str, str, Locality]] = {
        "uniform": ("UniformLocality()", "every value weighs the same: the PDP", UniformLocality()),
        "marginal": (
            "MarginalLocality(BinLimits.from_silverman_bins(data))",
            "values in the same bin weigh 1: the m-PDP",
            MarginalLocality(BinLimits.from_silverman_bins(column)),
        ),
        "kernel": (
            "NormalizedGaussianKernel(Bandwidth.from_widths(silverman_bandwidth(data)))",
            "the weight falls with the distance: the l-PDP",
            NormalizedGaussianKernel(Bandwidth.from_widths(silverman_bandwidth(column))),
        ),
        "delta": ("DeltaLocality()", "only the same value weighs", DeltaLocality()),
    }
    cases: dict[str, dict[str, Any]] = {}
    for key, (call, meaning, locality) in localities.items():
        cases[key] = {"call": call, "meaning": meaning, "references": {}}
        for reference in REFERENCES:
            point = np.array([reference])
            curve = locality.localities(point, X.reshape(-1, 1))
            at_data = locality.localities(point, column)
            top = float(curve.max()) or 1.0
            cases[key]["references"][repr(reference)] = {
                "curve": np.round(curve / top, 5).tolist(),
                "data": np.round(at_data / top, 5).tolist(),
                "max": repr(round(top, 4)),
            }
    return {
        "x": X.tolist(),
        "data": data.round(4).tolist(),
        "references": [repr(r) for r in REFERENCES],
        "localities": cases,
    }


FIGURE = weights
# The package page compares the localities; a class page shows its own.
PAGES = {
    "": ("compare", {}),
    "UniformLocality": ("one", {"locality": "uniform"}),
    "DeltaLocality": ("one", {"locality": "delta"}),
}
