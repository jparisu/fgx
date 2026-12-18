"""Abstract feature-configuration container for explanation feature selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy import ndarray
from numpy.typing import ArrayLike


class FeatureConfiguration(ABC):
    """Store one feature to study and the candidate values to assign to it.

    This base container keeps the public state shared by categorical and
    numerical feature configurations: the feature name being studied (one
    member of the paper's set ``S``) and the one-dimensional array of
    candidate values ``x_S`` that the explanation grid assigns to it.

    A configuration is immutable: :attr:`feature_values` is a read-only copy of
    the values given at construction, so contexts built from a configuration
    can safely cache everything derived from it.
    """

    def __init__(self, study_feature: str, feature_values: ndarray) -> None:
        """Initialize the feature configuration.

        Args:
            study_feature: Name of the feature to study.
            feature_values: One-dimensional array of candidate values for the
                studied feature. The array is copied and stored read-only.

        Raises:
            ValueError: If ``study_feature`` is empty, or if ``feature_values``
                is not one-dimensional or empty.
        """
        if study_feature == "":
            raise ValueError("study_feature must not be empty")

        values = np.array(feature_values, copy=True)
        if values.ndim != 1:
            raise ValueError("feature_values must be one-dimensional")
        if values.size == 0:
            raise ValueError("feature_values must not be empty")
        values.setflags(write=False)

        self._study_feature = study_feature
        self._feature_values = values

    @property
    def study_feature(self) -> str:
        """Return the name of the studied feature."""
        return self._study_feature

    @property
    def feature_values(self) -> ndarray:
        """Return the read-only one-dimensional array of candidate values."""
        return self._feature_values

    def encode(self, values: ArrayLike) -> ndarray:
        """Return the locality coordinates of ``values`` for this feature.

        Localities (kernels, bins) compare studied-feature values as numbers.
        This base implementation reads the values as floats, which is the
        coordinate of a numerical feature;
        :class:`~fgx.coring.configuring.featuring.CategoricalFeatureConfiguration.CategoricalFeatureConfiguration`
        overrides it with integer category codes.

        Args:
            values: Values of this feature (scalar or one-dimensional
                array-like, for example a dataset column).

        Returns:
            One-dimensional float array with one coordinate per value.

        Raises:
            ValueError: If ``values`` has more than one dimension or cannot be
                read as numbers.
        """
        try:
            coordinates = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Values of feature '{self.study_feature}' must be numeric") from error
        if coordinates.ndim > 1:
            raise ValueError("values must be a scalar or one-dimensional")
        return coordinates.reshape(-1)

    @classmethod
    @abstractmethod
    def from_default(cls, *args: object, **kwargs: object) -> Self:
        """Build a configuration from dataset-derived defaults.

        Args:
            *args: Subclass-specific positional arguments.
            **kwargs: Subclass-specific keyword arguments.

        Returns:
            The configuration.
        """
