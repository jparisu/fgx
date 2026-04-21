"""Numerical feature configuration helpers."""
# mypy: disable-error-code=override

from __future__ import annotations

import numpy as np
from pandas import DataFrame

from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality


class NumericalFeatureConfiguration(FeatureConfiguration):
    """Feature configuration for numerical study features.

    The default constructor derives candidate values from bin midpoints. When
    no explicit binning is provided, the bins come from
    :meth:`BinLimits.from_silverman`.
    """

    @classmethod
    def from_default(
        cls,
        dataset: DataFrame,
        feature: str,
        n_bins: int | None = None,
        locality: MarginalLocality | None = None,
    ) -> NumericalFeatureConfiguration:
        """Build a numerical configuration from dataset-derived default bins.

        By default, candidate values are derived from
        :meth:`BinLimits.from_silverman` applied to the selected feature column.
        The resulting bin midpoints become the candidate values. Callers may
        override this by providing ``n_bins`` for equal-width bins or a
        :class:`~fgx.mathing.localiting.marginalizing.MarginalLocality`
        instance whose relevant bin limits should be reused.

        Args:
            dataset: Reference dataset containing the numerical feature.
            feature: Name of the feature column to study.
            n_bins: Optional explicit number of equal-width bins.
            locality: Optional marginal locality whose bin limits should be
                reused for the selected feature.

        Raises:
            ValueError: If the feature is missing from the dataset, the feature
                column contains NaN values, or both ``n_bins`` and ``locality``
                are provided together.
        """
        _validate_feature_column(dataset=dataset, feature=feature)
        if n_bins is not None and locality is not None:
            raise ValueError("Provide either n_bins or locality, not both")

        feature_data = dataset[[feature]].to_numpy(dtype=float)
        if locality is not None:
            limits = _limits_from_locality(
                dataset=dataset,
                feature=feature,
                locality=locality,
            )
        elif n_bins is not None:
            limits = BinLimits.from_bins(feature_data, n_bins=n_bins).limits[0]
        else:
            limits = BinLimits.from_silverman(feature_data).limits[0]

        observed_min = float(dataset[feature].min())
        observed_max = float(dataset[feature].max())
        return cls(
            study_feature=feature,
            feature_values=np.clip(
                _midpoints_from_limits(limits),
                observed_min,
                observed_max,
            ),
        )


def _validate_feature_column(dataset: DataFrame, feature: str) -> None:
    """Validate numerical feature availability and missing values."""
    if feature not in dataset.columns:
        raise ValueError(f"Feature '{feature}' is missing from the dataset")
    if dataset[feature].isna().any():
        raise ValueError(f"Feature '{feature}' contains NaN values")


def _limits_from_locality(
    dataset: DataFrame,
    feature: str,
    locality: MarginalLocality,
) -> np.ndarray:
    """Return the bin limits to reuse for the selected feature."""
    limits_per_dim = locality.bin_limits
    feature_index_result = dataset.columns.get_loc(feature)
    if not isinstance(feature_index_result, int):
        raise ValueError("feature must map to a unique dataset column")
    feature_index = feature_index_result

    if len(limits_per_dim) == 1:
        return limits_per_dim[0]
    if len(limits_per_dim) == len(dataset.columns):
        return limits_per_dim[feature_index]

    raise ValueError(
        "locality bin limits must contain either one dimension or one per dataset column"
    )


def _midpoints_from_limits(limits: np.ndarray) -> np.ndarray:
    """Return the midpoint of each adjacent pair of bin limits."""
    return np.asarray((limits[:-1] + limits[1:]) / 2.0, dtype=float)
