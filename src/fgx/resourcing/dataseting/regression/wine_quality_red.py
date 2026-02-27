"""Red wine quality regression dataset."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fgx.resourcing.dataseting._shared import validate_use_columns

DEFAULT_WINE_QUALITY_RED_COLUMNS: tuple[str, ...] = (
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
    "quality",
)


def wine_quality_red(use_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load red wine quality data.

    Args:
        use_columns: Selected feature and target columns. Must include
            ``quality``.

    Returns:
        ``(X, y)`` where ``y`` is wine quality score.
    """
    selected_columns = validate_use_columns(use_columns, DEFAULT_WINE_QUALITY_RED_COLUMNS, "quality")

    url = "https://raw.githubusercontent.com/shrikant-temburwar/Wine-Quality-Dataset/master/winequality-red.csv"
    dataframe = pd.read_csv(url, sep=";")
    dataframe = dataframe[selected_columns]

    x_frame = dataframe.drop(columns=["quality"])
    y_series = dataframe["quality"]
    return x_frame, y_series
