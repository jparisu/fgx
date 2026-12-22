"""Package-private helpers shared by the datasetting modules."""

from __future__ import annotations

from collections.abc import Iterable
from importlib.resources import files

from pandas import DataFrame, Series, read_csv
from pandas.api.types import is_bool_dtype, is_numeric_dtype

_DATA_PACKAGE = "fgx.datasetting"
_DATA_DIRECTORY = "data"


def read_bundled_csv(filename: str) -> DataFrame:
    """Read a CSV file shipped inside the ``fgx.datasetting`` package.

    The file is located with :func:`importlib.resources.files`, so it is
    found from a source checkout, an installed wheel or a Pyodide
    (WebAssembly) environment alike.

    Args:
        filename: Name of the file inside ``fgx/datasetting/data/``.

    Returns:
        The file contents as a dataframe.

    Raises:
        FileNotFoundError: If the package does not contain the file.
    """
    resource = files(_DATA_PACKAGE).joinpath(_DATA_DIRECTORY).joinpath(filename)
    if not resource.is_file():
        raise FileNotFoundError(f"bundled dataset file '{filename}' is missing from fgx")
    with resource.open("r", encoding="utf-8") as handle:
        return read_csv(handle)


def is_categorical_column(column: Series) -> bool:
    """Return whether a column holds categories rather than numbers.

    Args:
        column: One feature column.

    Returns:
        ``True`` for string, object, category and boolean columns.
    """
    return bool(is_bool_dtype(column) or not is_numeric_dtype(column))


def categorical_columns(frame: DataFrame, declared: Iterable[str] = ()) -> list[str]:
    """Return the categorical columns of a frame, in column order.

    Args:
        frame: Feature dataframe.
        declared: Columns to treat as categorical even when they are numeric
            (for example integer-coded categories). Names that are not
            columns of ``frame`` are ignored.

    Returns:
        Every declared column plus every non-numeric column.
    """
    declared_set = {str(name) for name in declared}
    return [
        str(column)
        for column in frame.columns
        if str(column) in declared_set or is_categorical_column(frame[column])
    ]


def split_target(frame: DataFrame, target: str) -> tuple[DataFrame, Series]:
    """Split a dataframe into its feature columns and its target column.

    Args:
        frame: Dataframe with features and target.
        target: Name of the target column.

    Returns:
        The feature dataframe and the target series.

    Raises:
        ValueError: If ``target`` is missing or no feature column is left.
    """
    if target not in frame.columns:
        raise ValueError(f"target '{target}' is not a column of the dataframe")
    if frame.shape[1] < 2:
        raise ValueError("the dataframe needs at least one feature column besides the target")
    return frame.drop(columns=[target]), frame[target]


PAPER_CITATION = (
    "Paris-Uhryn, J., Martínez-Muñoz, G. and Alaíz, C. M. "
    "Distribution-Aware Feature Response Explanations. Manuscript submitted for publication."
)
"""Reference of the paper whose synthetic datasets and toy model fgx generates."""
