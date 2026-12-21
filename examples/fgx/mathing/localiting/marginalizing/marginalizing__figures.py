"""Data of the interactive figure of ``fgx.mathing.localiting.marginalizing``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality

EDGES = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
SMOOTHNESS = [0.0, 0.3, 0.7]
LIMITS = ["zero", "last", "extended"]
REFERENCES = [1.0, 5.0, 11.0]
X = np.round(np.linspace(-2.0, 12.0, 281), 4)


def bins() -> dict[str, Any]:
    """The weight of every value around a reference, for each smoothness and limits policy."""
    limits = BinLimits([EDGES])
    cases: dict[str, Any] = {}
    for smoothness in SMOOTHNESS:
        for policy in LIMITS:
            locality = MarginalLocality(limits, smoothness=smoothness, limits=policy)
            for reference in REFERENCES:
                curve = locality.localities(np.array([reference]), X.reshape(-1, 1))
                cases[f"{smoothness!r}|{policy}|{reference!r}"] = np.round(curve, 5).tolist()
    return {
        "x": X.tolist(),
        "edges": EDGES.tolist(),
        "smoothness": [repr(s) for s in SMOOTHNESS],
        "limits": LIMITS,
        "references": [repr(r) for r in REFERENCES],
        "cases": cases,
    }


FIGURE = bins
# The package page compares the smoothness values; the class pages show one at a time.
PAGES = {
    "": ("compare", {}),
    "MarginalLocality": ("one", {}),
    "BinLimits": ("one", {}),
}
