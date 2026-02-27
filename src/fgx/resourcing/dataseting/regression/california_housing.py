"""California Housing regression dataset."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.datasets import fetch_california_housing

from fgx.resourcing.dataseting._shared import validate_use_columns

DEFAULT_CALIFORNIA_HOUSING_COLUMNS: tuple[str, ...] = (
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
    "MedHouseVal",
)


def california_housing(use_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load California Housing data.

    Args:
        use_columns: Selected feature and target columns. Must include
            ``MedHouseVal``.

    Returns:
        ``(X, y)`` where ``y`` is ``MedHouseVal``.
    """
    selected_columns = validate_use_columns(use_columns, DEFAULT_CALIFORNIA_HOUSING_COLUMNS, "MedHouseVal")

    dataset = fetch_california_housing(as_frame=True)
    dataframe = dataset.frame[selected_columns]
    x_frame = dataframe.drop(columns=["MedHouseVal"])
    y_series = dataframe["MedHouseVal"]
    return x_frame, y_series
