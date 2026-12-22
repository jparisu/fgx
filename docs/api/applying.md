# fgx._applying

!!! warning "Work in progress"
    This package is private and a work in progress: its name starts with `_`,
    and its API may change or go away without notice.

The runner behind the [command line](../cli.md) and the [web app](../web-app.md):
one call loads the data, fits a model preset, explains it and returns the
figure with a Python script that repeats the run.

```python
from pathlib import Path

from fgx._applying import ApplicationConfiguration, run_application

configuration = ApplicationConfiguration(dataset="penguins", features=["island"], grid_size=20)
result = run_application(configuration)
print(result.metric_name, round(result.test_score, 3), result.features)
Path("penguins.png").write_bytes(result.image)
print(result.python_code.splitlines()[0])
```

A table works too. Set `dataset` to `None` and name the target:

```python
import numpy as np
import pandas as pd

from fgx._applying import ApplicationConfiguration, run_application

rng = np.random.default_rng(0)
table = pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200)})
table["y"] = np.sin(table["x1"]) + table["x2"]

configuration = ApplicationConfiguration(dataset=None, target="y", model="gradient_boosting")
result = run_application(configuration, table)
print(result.problem_type, result.features, result.warnings)
```

## Run

::: fgx._applying.ApplicationConfiguration.ApplicationConfiguration

::: fgx._applying.ApplicationResult.ApplicationResult

::: fgx._applying.application_running.run_application

## Tables

::: fgx._applying.table_reading.read_table

::: fgx._applying.table_profiling.profile_table

::: fgx._applying.table_profiling.profile_dataset

## Options

::: fgx._applying.application_options.application_options

## JSON API

::: fgx._applying.json_api
    options:
      show_root_heading: true
      members:
        - options_json
        - profile_dataset_json
        - profile_csv_json
        - run_json
