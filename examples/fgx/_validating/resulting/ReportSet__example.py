"""Several reports together: filter them and read one metric as a table."""

import pandas as pd

from fgx._validating import ReportSet, ValidationRunner, ValidationSuite
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import UniformLocality

data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "z": [0.0, 3.0, 0.0, 3.0, 0.0, 9.0]})
base = RegressionBaseConfiguration(lambda frame: (frame["x"] + frame["z"]).to_numpy(), data)
suite = ValidationSuite.from_product(
    [base],
    localities=[UniformLocality()],
    feature_configurations=[[NumericalFeatureConfiguration("x", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])]],
    ks=[2, 3],
    statistics=["mean", "median"],
    rng=0,
)
reports = ReportSet(ValidationRunner().run(suite))
print(len(reports), "reports,", len(reports.filter(statistic="median")), "with the median")
print(reports.query("mae", groupby="statistic").round(3))
