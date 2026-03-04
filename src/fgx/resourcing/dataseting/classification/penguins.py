"""Palmer Penguins classification dataset."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fgx.resourcing.dataseting._shared import validate_use_columns

DEFAULT_PENGUINS_COLUMNS: tuple[str, ...] = (
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "island",
    "species",
)


def penguins(use_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load Palmer Penguins data using numeric features by default.

    Args:
        use_columns: Selected feature and target columns. Must include
            ``species``.

    Returns:
        ``(X, y)`` where ``y`` is penguin species.
    """
    selected_columns = validate_use_columns(use_columns, DEFAULT_PENGUINS_COLUMNS, "species")

    url = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/master/inst/extdata/penguins.csv"
    dataframe = pd.read_csv(url)
    dataframe = dataframe[selected_columns].dropna()

    x_frame = dataframe.drop(columns=["species"])
    y_series = dataframe["species"]
    return x_frame, y_series
