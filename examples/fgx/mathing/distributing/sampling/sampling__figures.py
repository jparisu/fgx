"""Data of the interactive figure of ``fgx.mathing.distributing.sampling``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.distributing.parametrizing import GaussianDistribution
from fgx.mathing.distributing.sampling import (
    HistogramDistribution,
    KDEDistribution,
    WeightedHistogramDistribution,
    WeightedKDEDistribution,
)
from fgx.mathing.localiting import silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.mathing.randoming import RandomGenerator

SIZES = [30, 100, 400]
X = np.linspace(-4.0, 8.0, 361)
BINS = np.linspace(-6.0, 10.0, 33)  # bins of width 0.5 that hold every sample


def mixture(n: int) -> np.ndarray:
    """A seeded sample of two bumps: 60 % around 0, 40 % around 4."""
    rng = RandomGenerator(0)
    left = round(0.6 * n)
    return np.concatenate([rng.normal(0.0, 1.0, left), rng.normal(4.0, 0.7, n - left)])


def fitted() -> dict[str, Any]:
    """The histogram and the KDE of a sample of each size, with and without weights."""
    left, right = GaussianDistribution(0.0, 1.0), GaussianDistribution(4.0, 0.49)
    truth = 0.6 * left.pdfs(X) + 0.4 * right.pdfs(X)  # the density the samples come from
    cases = {}
    for n in SIZES:
        samples = mixture(n)
        weights = np.where(samples < 2.0, 1.0, 0.25)
        bins = MarginalLocality([BINS])
        kernel = NormalizedGaussianKernel(Bandwidth.from_widths(silverman_bandwidth(samples)))
        estimates: dict[str, tuple[str, Distribution]] = {
            "histogram": (
                "HistogramDistribution(samples, bins)",
                HistogramDistribution(samples, bins),
            ),
            "kde": ("KDEDistribution(samples, kernel)", KDEDistribution(samples, kernel)),
            "weighted histogram": (
                "WeightedHistogramDistribution(samples, bins, weights)",
                WeightedHistogramDistribution(samples, bins, weights),
            ),
            "weighted kde": (
                "WeightedKDEDistribution(samples, kernel, weights)",
                WeightedKDEDistribution(samples, kernel, weights),
            ),
        }
        cases[str(n)] = {
            "samples": samples.round(4).tolist(),
            "weights": weights.tolist(),
            "width": repr(np.round(silverman_bandwidth(samples), 3)),
            "estimates": {
                key: {
                    "call": call,
                    "pdf": np.round(distribution.pdfs(X), 5).tolist(),
                    "mean": repr(np.round(distribution.mean(), 3)),
                    "variance": repr(np.round(distribution.variance(), 3)),
                }
                for key, (call, distribution) in estimates.items()
            },
        }
    return {
        "x": X.round(4).tolist(),
        "truth": truth.round(5).tolist(),
        "sizes": SIZES,
        "cases": cases,
    }


FIGURE = fitted
# The package page compares the histogram and the KDE; a class page shows its own estimate.
PAGES = {
    "": ("compare", {}),
    "HistogramDistribution": ("one", {"estimate": "histogram"}),
    "KDEDistribution": ("one", {"estimate": "kde"}),
    "WeightedHistogramDistribution": ("one", {"estimate": "weighted histogram"}),
    "WeightedKDEDistribution": ("one", {"estimate": "weighted kde"}),
}
