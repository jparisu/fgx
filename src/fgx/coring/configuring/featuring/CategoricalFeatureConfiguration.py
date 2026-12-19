"""Categorical feature configuration helpers."""
# mypy: disable-error-code=override

from __future__ import annotations

from collections.abc import Hashable
from numbers import Real

import numpy as np
import pandas as pd
from numpy import ndarray
from numpy.typing import ArrayLike
from pandas import DataFrame

from fgx.coring.configuring._shared import column_label
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration

_DEFAULT_SMOOTHING = 0.1


class CategoricalFeatureConfiguration(FeatureConfiguration):
    """Feature configuration for categorical study features.

    The candidate values are the categories at which the explanation is
    evaluated. They may be strings, objects or numerically encoded categories,
    and they must be unique.

    ``smoothing`` is the Aitchison-Aitken parameter ``lambda`` of the paper's
    categorical kernel (paper Eq. (10)), used by the built-in ``"kernel"``
    locality::

        K(x_S, x_S^(i)) = 1 - lambda               if x_S == x_S^(i)
                          lambda / (gamma - 1)     otherwise

    with ``gamma`` the number of categories (the number of
    :attr:`feature_values`). ``lambda = 0`` keeps only the instances of the
    same category (the per-category conditional mean), and
    ``lambda = (gamma - 1) / gamma`` weighs every category equally (the PDP).
    """

    def __init__(
        self,
        study_feature: str,
        feature_values: ndarray,
        smoothing: float = _DEFAULT_SMOOTHING,
    ) -> None:
        """Initialize the categorical feature configuration.

        Args:
            study_feature: Name of the feature to study.
            feature_values: One-dimensional array of unique, non-missing
                categories.
            smoothing: Aitchison-Aitken ``lambda`` in
                ``[0, (gamma - 1) / gamma]`` (paper Eq. (10)). With a single
                category there is no other category to smooth towards, so any
                value in ``[0, 1]`` is accepted and has no effect.

        Raises:
            TypeError: If ``smoothing`` is not a real number.
            ValueError: If ``study_feature`` is empty, ``feature_values`` is
                not one-dimensional, is empty, has duplicated or missing
                categories, or ``smoothing`` is out of range.
        """
        super().__init__(study_feature, feature_values)
        categories = pd.Index(self.feature_values)
        if categories.hasnans:
            raise ValueError("feature_values must not contain missing categories")
        if not categories.is_unique:
            raise ValueError("feature_values must contain unique categories")
        self._categories = categories
        self._smoothing = _validate_smoothing(smoothing, len(categories))

    @property
    def smoothing(self) -> float:
        """Return the Aitchison-Aitken smoothing ``lambda`` (paper Eq. (10))."""
        return self._smoothing

    @property
    def n_categories(self) -> int:
        """Return the number of categories ``gamma``."""
        return len(self._categories)

    def encode(self, values: ArrayLike) -> ndarray:
        """Return the category code of each value.

        The code of a value is the position of its category in
        :attr:`feature_values`; a value that is not one of the categories
        (including a missing value) gets the code ``-1``. Localities compare
        these codes, so two values share a category exactly when their codes
        are equal.

        Args:
            values: Values of this feature (scalar or one-dimensional
                array-like, for example a dataset column).

        Returns:
            One-dimensional float array of codes in ``{-1, 0, ..., gamma - 1}``.

        Raises:
            ValueError: If ``values`` has more than one dimension.
        """
        array = values if isinstance(values, pd.Series) else np.asarray(values)
        if array.ndim > 1:
            raise ValueError("values must be a scalar or one-dimensional")
        codes = self._categories.get_indexer(np.asarray(array).reshape(-1))
        return np.asarray(codes, dtype=float)

    @classmethod
    def from_default(
        cls,
        dataset: DataFrame,
        feature: str,
        smoothing: float = _DEFAULT_SMOOTHING,
    ) -> CategoricalFeatureConfiguration:
        """Build a categorical configuration from the observed categories.

        The categories are the unique values present in the feature column,
        sorted when they are mutually comparable and in order of first
        appearance otherwise. String, object, ``category`` and numerically
        encoded columns are supported.

        Args:
            dataset: Reference dataset containing the categorical feature.
            feature: Name of the feature column to study. A column with a
                non-string label, such as the ``0`` of ``DataFrame(array)``,
                is named by its string, ``"0"`` (the label itself also works).
            smoothing: Aitchison-Aitken ``lambda`` (see :attr:`smoothing`).

        Returns:
            The categorical feature configuration.

        Raises:
            TypeError: If ``smoothing`` is not a real number.
            ValueError: If the feature is missing from the dataset or names
                more than one column, the selected column contains NaN
                values, or ``smoothing`` is out of range.
        """
        name = str(feature)
        label = _validate_feature_column(dataset=dataset, feature=name)
        observed = np.asarray(dataset[label].unique())
        try:
            categories = np.sort(observed, kind="stable")
        except TypeError:
            categories = observed
        return cls(study_feature=name, feature_values=categories, smoothing=smoothing)


def _validate_smoothing(smoothing: object, n_categories: int) -> float:
    """Return ``smoothing`` when it is a valid Aitchison-Aitken ``lambda``."""
    if isinstance(smoothing, bool) or not isinstance(smoothing, Real):
        raise TypeError("smoothing must be a real number")
    value = float(smoothing)
    upper = 1.0 if n_categories < 2 else (n_categories - 1) / n_categories
    if not np.isfinite(value) or value < 0.0 or value > upper:
        raise ValueError(
            f"smoothing must be in [0, {upper}] for {n_categories} categories, got {value}"
        )
    return value


def _validate_feature_column(dataset: DataFrame, feature: str) -> Hashable:
    """Return the column label of a categorical feature after checking its values."""
    try:
        label = column_label(dataset, feature)
    except KeyError:
        raise ValueError(f"Feature '{feature}' is missing from the dataset") from None
    column = dataset[label]
    if isinstance(column, DataFrame):
        raise ValueError(f"Feature '{feature}' names more than one dataset column")
    if column.isna().any():
        raise ValueError(f"Feature '{feature}' contains NaN values")
    return label
