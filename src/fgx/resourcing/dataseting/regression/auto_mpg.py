"""Auto MPG regression dataset."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fgx.resourcing.dataseting._shared import validate_use_columns

DEFAULT_AUTO_MPG_COLUMNS: tuple[str, ...] = (
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "mpg",
)


def auto_mpg(use_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load and clean Auto MPG data.

    Args:
        use_columns: Selected feature and target columns. Must include ``mpg``.

    Returns:
        ``(X, y)`` where ``y`` is miles per gallon.
    """
    selected_columns = validate_use_columns(use_columns, DEFAULT_AUTO_MPG_COLUMNS, "mpg")

    url = "https://raw.githubusercontent.com/plotly/datasets/master/auto-mpg.csv"
    dataframe = pd.read_csv(url, na_values=["?"])
    dataframe.columns = [column.strip().replace(" ", "_").replace("-", "_") for column in dataframe.columns]
    dataframe = dataframe.dropna()

    if "car_name" in dataframe.columns:
        dataframe = dataframe.drop(columns=["car_name"])

    dataframe = dataframe[selected_columns]
    x_frame = dataframe.drop(columns=["mpg"])
    y_series = dataframe["mpg"]
    return x_frame, y_series
