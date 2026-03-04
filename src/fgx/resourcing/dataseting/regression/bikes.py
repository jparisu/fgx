"""Bike sharing regression dataset."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fgx.resourcing.dataseting._shared import validate_use_columns

DEFAULT_BIKES_COLUMNS: tuple[str, ...] = ("temp", "hum", "windspeed", "mnth", "yr", "cnt")


def bikes(use_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load and preprocess bike sharing demand data.

    Args:
        use_columns: Selected feature and target columns. Must include ``cnt``.

    Returns:
        ``(X, y)`` where ``y`` is the bike count ``cnt``.
    """
    selected_columns = validate_use_columns(use_columns, DEFAULT_BIKES_COLUMNS, "cnt")

    url = "https://raw.githubusercontent.com/christophM/interpretable-ml-book/master/data/bike.csv"
    dataframe = pd.read_csv(url)
    dataframe = dataframe[selected_columns].copy()

    # Convert months to numbers
    month_map = {
        "JAN": 1,
        "FEB": 2,
        "MAR": 3,
        "APR": 4,
        "MAY": 5,
        "JUN": 6,
        "JUL": 7,
        "AUG": 8,
        "SEP": 9,
        "OCT": 10,
        "NOV": 11,
        "DEC": 12,
    }
    if "mnth" in dataframe.columns:
        normalized_month = dataframe["mnth"].astype(str).str.upper()
        dataframe["mnth"] = normalized_month.map(month_map).fillna(dataframe["mnth"])

    x_frame = dataframe.drop(columns=["cnt"])
    y_series = dataframe["cnt"]
    return x_frame, y_series
