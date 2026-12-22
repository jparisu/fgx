"""The result of a regression validation: each held-out row, its errors and its metrics."""

import pandas as pd

from fgx._validating import ValidationConfiguration, ValidationRunner
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import UniformLocality

data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0], "z": [0.0, 1.0, 0.0, 1.0, 0.0]})
base = RegressionBaseConfiguration(lambda frame: (2 * frame["x"] + frame["z"]).to_numpy(), data)
x = NumericalFeatureConfiguration("x", [0.0, 1.0, 2.0, 3.0, 4.0])
configuration = ValidationConfiguration(base, UniformLocality(), [x], k=-1, statistic="mean")
(report,) = ValidationRunner().run(configuration)

print("errors", report.errors().round(2))
print(f"explanation  MAE {report.mae():.2f}  RMSE {report.rmse():.2f}  R2 {report.r2():.2f}")
print(f"mean guess   MAE {report.mean_baseline_mae():.2f}  R2 {report.mean_baseline_r2():.2f}")
print(f"nearest row  MAE {report.nn_baseline_mae():.2f}")
