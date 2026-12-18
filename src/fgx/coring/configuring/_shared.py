"""Package-private helpers shared by the configuring classes."""

from __future__ import annotations

from collections.abc import Hashable

from pandas import DataFrame


def column_label(frame: DataFrame, feature: str) -> Hashable:
    """Return the column label of ``frame`` whose name is ``feature``.

    Feature names are strings (see :meth:`BaseConfiguration.features`), while a
    DataFrame may use other labels, for example the integers of
    ``DataFrame(array)``; the label whose ``str`` equals ``feature`` is used.

    Args:
        frame: DataFrame holding the feature column.
        feature: Feature name.

    Returns:
        The matching column label.

    Raises:
        KeyError: If no column is named ``feature``.
    """
    if feature in frame.columns:
        return feature
    for label in frame.columns:
        if str(label) == feature:
            return label
    raise KeyError(feature)
