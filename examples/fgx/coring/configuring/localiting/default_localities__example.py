"""The three localities an explanation gets by default: PDP, m-PDP and l-PDP."""

import pandas as pd

from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.configuring.localiting import default_localities

data = pd.DataFrame({"month": [1.0, 4.0, 7.0, 10.0, 12.0, 2.0]})
month = NumericalFeatureConfiguration("month", [1.0, 6.0, 12.0])

localities = default_localities(data, [month], periods={"month": 12}, bandwidth_factor=2.0)
for name, configuration in localities.items():
    print(f"{name:9}", configuration)
