"""Data of the interactive figure of ``fgx.explaining.summarizing``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.configuring.localiting import default_localities
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import SCENARIOS, toy_regression_model
from fgx.explaining.summarizing import ExplanationSummary1D

FACTORS = [0.5, 1.0, 2.0]  # bandwidth factors of the l-PDP kernel
POINTS = 60  # grid values of x1
SHOWN = 200  # data points drawn


def rounded(values: Any) -> list[float]:
    """Plain floats, rounded for a small data file."""
    return np.round(np.asarray(values, dtype=float), 4).tolist()


def summaries() -> dict[str, Any]:
    """The l-PDP of x1 with its band and reliability, per synthetic dataset and bandwidth."""
    cases = {}
    for scenario in SCENARIOS:
        data = SyntheticRegressionDatasetAsset(scenario, rng=0).feature_dataframe()
        base = RegressionBaseConfiguration(toy_regression_model, data)
        x1 = NumericalFeatureConfiguration.from_default(data, "x1", grid_size=POINTS)
        lpdp = {}
        for factor in FACTORS:
            localities = default_localities(data, [x1], bandwidth_factor=factor)
            context = ExplanationContext(ExplanationConfiguration(base, [x1], localities))
            summary = ExplanationSummary1D(context.generate("kernel"))
            band = summary.band("std", k=1.0)
            lpdp[repr(factor)] = {
                "y": rounded(summary.pdp_curve().y),
                "lower": rounded(band.lower),
                "upper": rounded(band.upper),
                "reliability": rounded(summary.reliability()),
            }
        shown = data.iloc[:SHOWN]
        cases[scenario] = {
            "x": rounded(x1.feature_values),
            "points": {"x": rounded(shown["x1"]), "y": rounded(toy_regression_model(shown))},
            "lpdp": lpdp,
        }
    return {"scenarios": list(SCENARIOS), "factors": [repr(f) for f in FACTORS], "cases": cases}


FIGURE = summaries
# The l-PDP of one feature with one standard deviation and its reliability.
PAGES = {
    "": ("summary", {}),
    "ExplanationSummary1D": ("summary", {}),
}
