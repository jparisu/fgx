"""How close two points of the studied features are: kernels, bins, covariances and products."""

import numpy as np
import pandas as pd

from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.localiting import LocalityConfiguration
from fgx.mathing.localiting.kerneling import EpanechnikovKernel

rng = np.random.default_rng(0)
temp = rng.normal(20.0, 5.0, 200)
data = pd.DataFrame(
    {
        "temp": temp,
        "hum": 0.9 - 0.02 * temp + rng.normal(0.0, 0.05, 200),  # correlated with temp
        "month": rng.integers(1, 13, 200).astype(float),
        "season": rng.choice(["winter", "summer"], 200),
    }
)
temp_f = NumericalFeatureConfiguration.from_default(data, "temp")
hum_f = NumericalFeatureConfiguration.from_default(data, "hum")
month_f = NumericalFeatureConfiguration("month", np.arange(1.0, 13.0))
season_f = CategoricalFeatureConfiguration.from_default(data, "season")

# One kernel per feature, multiplied: Silverman widths, a cyclic month, a categorical factor.
kernel = LocalityConfiguration.from_kernel(
    data, [month_f, season_f], kernel=EpanechnikovKernel, periods={"month": 12}, smoothing=0.2
)
print(kernel, kernel.locality.locality([12.0, 0.0], [1.0, 0.0]))  # December is next to January

# One kernel with the full covariance: it stretches along the temp-hum correlation.
joint = LocalityConfiguration.from_covariance(data, [temp_f, hum_f])
print(joint.locality.bandwidth.matrix.round(4))

# Any localities multiply over disjoint features.
both = LocalityConfiguration.from_product(
    [joint, LocalityConfiguration.from_kernel(data, [season_f])]
)
print(both.study_features, both.locality.dimensions)
