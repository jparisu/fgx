"""Diabetes progression regression dataset."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.datasets import load_diabetes

from fgx.resourcing.dataseting._shared import validate_use_columns

DEFAULT_DIABETES_COLUMNS: tuple[str, ...] = (
    "age",
    "sex",
    "bmi",
    "bp",
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "target",
)


def diabetes(use_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load diabetes dataset.

    Args:
        use_columns: Selected feature and target columns. Must include
            ``target``.

    Returns:
        ``(X, y)`` where ``y`` is the disease progression target.
    """
    selected_columns = validate_use_columns(use_columns, DEFAULT_DIABETES_COLUMNS, "target")

    dataset = load_diabetes(as_frame=True)
    dataframe = dataset.frame[selected_columns]
    x_frame = dataframe.drop(columns=["target"])
    y_series = dataframe["target"]
    return x_frame, y_series
