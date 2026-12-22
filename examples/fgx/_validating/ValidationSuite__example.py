"""Every combination of the settings to compare, all with the same folds."""

import pandas as pd

from fgx._validating import ValidationSuite
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import DeltaLocality, UniformLocality

data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
base = RegressionBaseConfiguration(lambda frame: frame["x"].to_numpy(), data)
suite = ValidationSuite.from_product(
    [base],
    localities=[UniformLocality(), DeltaLocality()],
    feature_configurations=[[NumericalFeatureConfiguration("x", [0.0, 1.0, 2.0, 3.0])]],
    ks=[2, 4],
    statistics=["mean", "median"],
    rng=0,
)
print(len(suite), "configurations")  # 2 localities x 2 fold counts x 2 statistics
for configuration in list(suite)[:3]:
    print(type(configuration.locality).__name__, configuration.k, configuration.statistic)
