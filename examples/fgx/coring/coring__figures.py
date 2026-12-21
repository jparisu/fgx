"""Data of the interactive figures of ``fgx.coring``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.configuring.localiting import default_localities
from fgx.coring.summarizing import ExplanationSummary
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import SCENARIOS, toy_regression_model

FACTORS = [0.5, 1.0, 2.0]  # bandwidth factors of the l-PDP kernel
POINTS = 60  # grid values of x1
SHOWN = 200  # data points drawn


def rounded(values: Any) -> list[float]:
    """Plain floats, rounded for a small data file."""
    return np.round(np.asarray(values, dtype=float), 4).tolist()


def summary(
    base: RegressionBaseConfiguration, data: Any, factor: float, locality: str
) -> ExplanationSummary:
    """The summary of x1 for one locality and one bandwidth factor."""
    x1 = NumericalFeatureConfiguration.from_default(data, "x1", n_points=POINTS)
    localities = default_localities(data, [x1], bandwidth_factor=factor)
    configuration = ExplanationConfiguration(base, [x1], localities)
    explanation = ExplanationContext(configuration).generate(locality)
    return ExplanationSummary(explanation, "x1")


def scenarios() -> dict[str, Any]:
    """PDP, m-PDP and l-PDP of x1 for the toy model on each synthetic dataset of the paper."""
    cases = {}
    for scenario in SCENARIOS:
        data = SyntheticRegressionDatasetAsset(scenario, rng=0).feature_dataframe()
        base = RegressionBaseConfiguration(toy_regression_model, data)
        pdp = summary(base, data, 1.0, "uniform")
        lpdp = {}
        for factor in FACTORS:
            kernel = summary(base, data, factor, "kernel")
            band = kernel.band("std", k=1.0)
            lpdp[repr(factor)] = {
                "y": rounded(kernel.pdp_curve().y),
                "lower": rounded(band.lower),
                "upper": rounded(band.upper),
                "reliability": rounded(kernel.reliability()),
            }
        shown = data.iloc[:SHOWN]
        cases[scenario] = {
            "x": rounded(pdp.feature_values()),
            "points": {"x": rounded(shown["x1"]), "y": rounded(toy_regression_model(shown))},
            "pdp": rounded(pdp.pdp_curve().y),
            "mpdp": rounded(summary(base, data, 1.0, "marginal").pdp_curve().y),
            "lpdp": lpdp,
        }
    return {"scenarios": list(SCENARIOS), "factors": [repr(f) for f in FACTORS], "cases": cases}


FIGURE = scenarios
# The package page compares the three techniques; the class pages show one aspect each.
PAGES = {
    "": ("compare", {}),
    "ExplanationContext": ("compare", {}),
    "summarizing/ExplanationSummary": ("summary", {}),
    "configuring/featuring/NumericalFeatureConfiguration": ("bandwidth", {}),
}
