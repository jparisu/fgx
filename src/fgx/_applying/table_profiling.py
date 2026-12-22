"""Describe the columns of a table, so a user can choose the target and the feature types."""

from __future__ import annotations

from typing import Any

from pandas import DataFrame, Series

from fgx._applying._shared import (
    DEFAULT_TABLE_NAME,
    class_labels,
    guess_problem_type,
    infer_column_types,
    is_text_column,
    load_bundled,
)
from fgx.datasetting import ClassificationDatasetAsset, DatasetMetadata
from fgx.mathing.randoming import RandomGenerator

_EXAMPLES = 5


def profile_table(
    table: DataFrame,
    name: str = DEFAULT_TABLE_NAME,
    *,
    metadata: DatasetMetadata | None = None,
) -> dict[str, Any]:
    """Describe a table and suggest a type for each column.

    The suggested types are the ones a run uses when ``categorical_features``
    and ``cyclic_features`` are not given: the dataset metadata for a bundled
    dataset, and for a table text columns and numeric columns with at most two
    distinct whole numbers are categorical.

    Args:
        table: The table, target column included.
        name: Name of the table (a dataset or file name).
        metadata: Metadata of a bundled dataset, which gives the task, the
            target, the credit and the column types; ``None`` for a table.

    Returns:
        A JSON-ready mapping with ``name``, ``task`` and ``target`` (``None``
        without metadata), ``n_rows``, ``n_columns``, ``credit`` (empty without
        metadata) and ``columns``: one mapping per column with ``name``,
        ``kind`` (``"numerical"`` or ``"categorical"``), ``n_unique``,
        ``n_missing``, ``examples`` (up to five distinct values, as text),
        ``suggested_type`` (``"numerical"``, ``"categorical"`` or
        ``"cyclic"``), ``period`` (a number for a cyclic column, else
        ``None``) and ``class_labels`` (the classes a run names when the
        column is a classification target, for example ``"2"`` for ``2.0``;
        ``None`` for a column with no value or more than 50 distinct values),
        ``task`` (the task the column calls for as the target, judged from
        every value as a run does: ``"regression"`` or ``"classification"``).

    Raises:
        TypeError: If ``table`` is not a DataFrame.
    """
    if not isinstance(table, DataFrame):
        raise TypeError(f"table must be a pandas DataFrame, got {type(table).__name__}")
    categorical, cyclic = infer_column_types(table, metadata)
    columns = [
        _column_profile(str(column), table[column], categorical, cyclic) for column in table.columns
    ]
    return {
        "name": name,
        "task": None if metadata is None else metadata.task,
        "target": None if metadata is None else metadata.target,
        "n_rows": len(table),
        "n_columns": int(table.shape[1]),
        "credit": "" if metadata is None else metadata.credit(),
        "columns": columns,
    }


def profile_dataset(name: str) -> dict[str, Any]:
    """Describe a bundled dataset with :func:`profile_table`.

    Generated datasets are drawn with seed ``0``. The ``class_labels`` of the
    default target of a classification dataset are its class names (for
    example ``"setosa"`` instead of the code ``"0"``), as a run names them.

    Args:
        name: Dataset name (see :func:`~fgx.datasetting.dataset_names`).

    Returns:
        The profile, with the dataset's task, default target and credit.

    Raises:
        ValueError: If the name is unknown.
    """
    asset = load_bundled(name, RandomGenerator(0))
    metadata = asset.metadata()
    profile = profile_table(asset.full_dataframe(), name, metadata=metadata)
    names = asset.class_names() if isinstance(asset, ClassificationDatasetAsset) else None
    for column in profile["columns"]:
        if column["name"] == metadata.target and names:
            column["class_labels"] = _named_classes(column["class_labels"], names)
    return profile


def _named_classes(labels: list[str] | None, names: list[str]) -> list[str] | None:
    """Return the class names a run reports for a dataset whose target has codes.

    The names replace codes of the same count (as
    :class:`~fgx.datasetting.DatasetPipeline` does); labels that already are
    the names keep their sorted order.
    """
    if labels is None or len(labels) != len(names) or set(labels) == set(names):
        return labels
    return list(names)


def _column_profile(
    name: str, column: Series, categorical: list[str], cyclic: dict[str, float]
) -> dict[str, Any]:
    """Return the profile of one column."""
    observed = column.dropna()
    examples = [_example_text(value) for value in observed.drop_duplicates()[:_EXAMPLES]]
    if name in cyclic:
        suggested = "cyclic"
    elif name in categorical:
        suggested = "categorical"
    else:
        suggested = "numerical"
    return {
        "name": name,
        "kind": "categorical" if is_text_column(column) else "numerical",
        "n_unique": int(observed.nunique()),
        "n_missing": int(column.isna().sum()),
        "examples": examples,
        "suggested_type": suggested,
        "period": cyclic.get(name),
        "class_labels": class_labels(column),
        "task": guess_problem_type(column),
    }


def _example_text(value: object) -> str:
    """Return the text of an example value (``8.18``, ``1``, ``WINTER``)."""
    if hasattr(value, "item"):
        value = value.item()
    return str(value)
