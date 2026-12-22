"""Package-private helpers shared by the configuring classes."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from pandas import DataFrame

if TYPE_CHECKING:
    from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration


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


def studied_points(frame: DataFrame, configurations: Sequence[FeatureConfiguration]) -> np.ndarray:
    """Return the studied-feature coordinates of every row of ``frame``.

    Column ``j`` is the coordinate of the ``j``-th configured feature (see
    :meth:`FeatureConfiguration.encode`): numerical features keep their values,
    categorical features use their category codes (``-1`` for a value that is
    not one of the configured categories).

    Args:
        frame: Reference dataset.
        configurations: Studied features, in order.

    Returns:
        Read-only float array of shape ``(N, |S|)``.

    Raises:
        KeyError: If a studied feature is not a column of ``frame``.
        ValueError: If a studied categorical column has missing values, or a
            studied numerical column has missing or infinite values.
    """
    columns: list[np.ndarray] = []
    for configuration in configurations:
        column = frame[column_label(frame, configuration.study_feature)]
        if bool(column.isna().any()):
            raise ValueError(
                f"Studied feature '{configuration.study_feature}' contains missing values; "
                "impute or drop them before explaining"
            )
        coordinates = configuration.encode(column)
        if not np.all(np.isfinite(coordinates)):
            raise ValueError(
                f"Studied feature '{configuration.study_feature}' contains infinite values; "
                "drop them before explaining"
            )
        columns.append(coordinates)
    if columns:
        points = np.column_stack(columns).astype(float)
    else:
        points = np.empty((len(frame), 0), dtype=float)
    points.setflags(write=False)
    return points
