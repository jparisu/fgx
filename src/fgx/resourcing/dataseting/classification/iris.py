"""Iris classification dataset."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.datasets import load_iris

from fgx.resourcing.dataseting._shared import validate_use_columns

DEFAULT_IRIS_COLUMNS: tuple[str, ...] = (
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
    "species",
)


def iris(use_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load iris data with species labels as strings.

    Args:
        use_columns: Selected feature and target columns. Must include
            ``species``.

    Returns:
        ``(X, y)`` where ``y`` is species name.
    """
    selected_columns = validate_use_columns(use_columns, DEFAULT_IRIS_COLUMNS, "species")

    dataset = load_iris(as_frame=True)
    dataframe = dataset.frame.copy()
    dataframe["species"] = dataframe["target"].map(lambda idx: dataset.target_names[idx])
    dataframe = dataframe.drop(columns=["target"])

    dataframe = dataframe[selected_columns]
    x_frame = dataframe.drop(columns=["species"])
    y_series = dataframe["species"]
    return x_frame, y_series
