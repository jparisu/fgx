"""Configuration container for a single validation run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.mathing.localiting.Locality import Locality

_SUPPORTED_STATISTICS = {"mean", "median", "mode"}


@dataclass(frozen=True)
class ValidationConfiguration:
    """Immutable parameters required to execute one validation run.

    Constructor arguments:
        base_configuration: Model-and-dataset configuration used for validation.
        locality: Either a concrete :class:`Locality` instance, or a callable
            receiving the fold-specific :class:`BaseConfiguration` and
            returning a concrete :class:`Locality`.
        feature_configurations: Feature configurations to study in the run.
        k: Number of folds. Use ``-1`` for leave-one-out.
        statistic: Reduction label, one of ``"mean"``, ``"median"``, or
            ``"mode"``.
    """

    base_configuration: BaseConfiguration
    locality: Locality | Callable[[BaseConfiguration], Locality]
    feature_configurations: list[FeatureConfiguration]
    k: int
    statistic: str

    def __post_init__(self) -> None:
        """Validate the configuration values at construction time."""
        if not isinstance(self.base_configuration, BaseConfiguration):
            raise ValueError("base_configuration must be a BaseConfiguration")

        is_locality_instance = isinstance(self.locality, Locality)
        if not is_locality_instance and not callable(self.locality):
            raise ValueError("locality must be a Locality or a callable")

        if len(self.feature_configurations) == 0:
            raise ValueError("feature_configurations must not be empty")
        if not all(
            isinstance(feature_configuration, FeatureConfiguration)
            for feature_configuration in self.feature_configurations
        ):
            raise ValueError("feature_configurations must only contain FeatureConfiguration")

        if not isinstance(self.k, int) or isinstance(self.k, bool):
            raise ValueError("k must be an integer")
        if self.k == 0 or self.k < -1:
            raise ValueError("k must be -1 or a strictly positive integer")

        if self.statistic not in _SUPPORTED_STATISTICS:
            raise ValueError("statistic must be one of: mean, median, mode")
