"""Data of the interactive figure of ``fgx._validating``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx._validating import ValidationRunner, ValidationSuite
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting.synthetic_scenarios import SCENARIOS, sample_scenario, toy_regression_model
from fgx.mathing.localiting import Locality, UniformLocality, silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality

ROWS = 150
FOLDS = 5


def localities(rows: np.ndarray) -> dict[str, Locality]:
    """The localities compared: all rows, the same bins, and three kernel widths."""
    widths = silverman_bandwidth(rows)
    bins = BinLimits.from_silverman_bins(rows)
    kernels = {
        f"kernel, width x {factor}": GaussianKernel(Bandwidth.from_widths(widths * factor))
        for factor in (0.5, 1.0, 2.0)
    }
    same_bins = MarginalLocality(bins, dimension_independence="multiplication")
    return {"all rows": UniformLocality(), "same bins": same_bins, **kernels}


def validations() -> dict[str, Any]:
    """Held-out rows of the toy model on each synthetic dataset, for each locality."""
    cases: dict[str, Any] = {}
    for scenario in SCENARIOS:
        data = sample_scenario(scenario, n=ROWS, rng=0)
        base = RegressionBaseConfiguration(toy_regression_model, data)
        chosen = localities(data.to_numpy(dtype=float))
        x1 = NumericalFeatureConfiguration.from_default(data, "x1", grid_size=15)
        suite = ValidationSuite.from_product(
            [base], list(chosen.values()), [[x1]], [FOLDS], ["mean"], rng=0
        )
        cases[scenario] = {}
        for name, report in zip(chosen, ValidationRunner().run(suite), strict=True):
            cases[scenario][name] = {
                "model": np.round(np.ravel(report.actual_values()), 3).tolist(),
                "explained": np.round(np.ravel(report.explanation_values()), 3).tolist(),
                "mae": round(float(report.mae()), 4),
                "r2": round(float(report.r2()), 4),
            }
    return {"rows": ROWS, "folds": FOLDS, "scenarios": list(SCENARIOS), "cases": cases}


FIGURE = validations
PAGES = {
    "": ("compare", {}),
    "ValidationSuite": ("compare", {}),
    "ValidationRunner": ("compare", {}),
    "reporting/RegressionReport": ("compare", {}),
    "resulting/ReportSet": ("compare", {}),
}
