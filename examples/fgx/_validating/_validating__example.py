"""Do nearby rows explain a held-out row better than all rows? Hold rows out and compare."""

import pandas as pd

from fgx._validating import ReportSet, ValidationRunner, ValidationSuite
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import UniformLocality, silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.randoming import RandomGenerator

rng = RandomGenerator(0)
x1 = rng.uniform(0.0, 1.0, 80)
data = pd.DataFrame({"x1": x1, "x2": x1 + rng.normal(0.0, 0.1, 80)})
base = RegressionBaseConfiguration(lambda frame: (frame["x1"] * frame["x2"]).to_numpy(), data)
kernel = GaussianKernel(Bandwidth.from_widths(silverman_bandwidth(data.to_numpy())))

suite = ValidationSuite.from_product(
    [base],
    localities=[UniformLocality(), kernel],
    feature_configurations=[[NumericalFeatureConfiguration.from_default(data, "x1", grid_size=20)]],
    ks=[5],
    statistics=["mean"],
    rng=0,
)
reports = ReportSet(ValidationRunner().run(suite))
for report, name in zip(reports, ["all rows", "nearby rows"], strict=True):
    print(f"{name:12} MAE {report.mae():.3f}   R2 {report.r2():.3f}")
