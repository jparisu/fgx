"""Describes each column of a table and suggests its type, so a user can pick the target."""

import pandas as pd

from fgx._applying import profile_table

table = pd.DataFrame(
    {"size": [50.5, 80.0, 120.0, 95.5], "city": ["Madrid", "Paris", "Madrid", None]}
)
profile = profile_table(table, "homes")
print(profile["name"], profile["n_rows"], "rows")
for column in profile["columns"]:
    print(column)
