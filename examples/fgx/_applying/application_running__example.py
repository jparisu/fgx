"""Explain a table of your own: name the target, and the rest is decided for you."""

import numpy as np
import pandas as pd

from fgx._applying import ApplicationConfiguration, run_application
from fgx.mathing.randoming import RandomGenerator

rng = RandomGenerator(0)
size = rng.uniform(40.0, 200.0, 300)
table = pd.DataFrame({"size": size, "age": rng.uniform(0.0, 60.0, 300)})
table["price"] = 2.0 * table["size"] - 0.8 * table["age"] + rng.normal(0.0, 8.0, 300)

configuration = ApplicationConfiguration(dataset=None, target="price", grid_size=40)
result = run_application(configuration, table)
print(result.problem_type, result.features, result.metric_name, np.round(result.test_score, 3))
