"""Data of the figure of ``fgx.mathing.distributing.parametrizing``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.distributing.parametrizing import (
    ExponentialDistribution,
    GaussianDistribution,
    UniformDistribution,
)

# The distributions the figure offers, three parameter choices each.
CHOICES: dict[str, list[tuple[str, Distribution]]] = {
    "UniformDistribution": [
        ("UniformDistribution(0.0, 1.0)", UniformDistribution(0.0, 1.0)),
        ("UniformDistribution(-1.0, 3.0)", UniformDistribution(-1.0, 3.0)),
        ("UniformDistribution(2.0, 2.5)", UniformDistribution(2.0, 2.5)),
    ],
    "GaussianDistribution": [
        ("GaussianDistribution(0.0, 1.0)", GaussianDistribution(0.0, 1.0)),
        ("GaussianDistribution(1.5, 0.25)", GaussianDistribution(1.5, 0.25)),
        ("GaussianDistribution(0.0, 4.0)", GaussianDistribution(0.0, 4.0)),
    ],
    "ExponentialDistribution": [
        ("ExponentialDistribution(0.5)", ExponentialDistribution(0.5)),
        ("ExponentialDistribution(1.0)", ExponentialDistribution(1.0)),
        ("ExponentialDistribution(2.0)", ExponentialDistribution(2.0)),
    ],
}
X = np.linspace(-4.0, 6.0, 401)
EDGES = np.linspace(-4.0, 6.0, 41)
N_SAMPLE = 500
MEANS = [0.5, 1.0, 2.0]  # the comparison: mean m and variance m ** 2 for the three families


def densities() -> dict[str, Any]:
    """Density, cumulative probability, moments and a seeded sample of each choice."""
    families: dict[str, list[dict[str, Any]]] = {}
    for family, choices in CHOICES.items():
        families[family] = []
        for call, distribution in choices:
            sample = np.ravel(distribution.sample(N_SAMPLE, rng=0))
            counts, _ = np.histogram(sample, bins=EDGES)
            width = float(EDGES[1] - EDGES[0])
            families[family].append(
                {
                    "call": call,
                    "pdf": np.round(distribution.pdfs(X), 5).tolist(),
                    "cdf": np.round(distribution.cdfs(X), 5).tolist(),
                    "mean": float(np.ravel(distribution.mean())[0]),
                    "variance": float(np.ravel(distribution.variance())[0]),
                    "sample": (counts / (N_SAMPLE * width)).round(5).tolist(),
                    "calls": [
                        ["mean()", repr(distribution.mean())],
                        ["variance()", repr(distribution.variance())],
                        [
                            "sample(3, rng=0)",
                            repr(np.ravel(distribution.sample(3, rng=0)).round(3)),
                        ],
                    ],
                }
            )
    return {
        "x": X.round(4).tolist(),
        "edges": EDGES.round(4).tolist(),
        "n": N_SAMPLE,
        "families": families,
        "matched": matched(),
    }


def matched() -> dict[str, Any]:
    """The three distributions with the same mean ``m`` and variance ``m ** 2``, for each m."""
    cases = {}
    for m in MEANS:
        half = np.sqrt(3.0) * m  # a uniform of half-width sqrt(3) m has variance m ** 2
        choices = {
            "UniformDistribution": (
                f"UniformDistribution({m - half:.3f}, {m + half:.3f})",
                UniformDistribution(m - half, m + half),
            ),
            "GaussianDistribution": (
                f"GaussianDistribution({m!r}, {m * m!r})",
                GaussianDistribution(m, m * m),
            ),
            "ExponentialDistribution": (
                f"ExponentialDistribution({1 / m!r})",
                ExponentialDistribution(1 / m),
            ),
        }
        cases[repr(m)] = {
            family: {
                "call": call,
                "pdf": np.round(distribution.pdfs(X), 5).tolist(),
                "cdf": np.round(distribution.cdfs(X), 5).tolist(),
                "moments": [repr(distribution.mean()), repr(distribution.variance())],
            }
            for family, (call, distribution) in choices.items()
        }
    return cases


FIGURE = densities
# The package page compares the three families at the same moments; a class page shows its own.
PAGES = {"": ("compare", {}), **{name: ("one", {"family": name}) for name in CHOICES}}
