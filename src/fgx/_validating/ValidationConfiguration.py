"""Configuration container for a single validation run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.mathing.localiting.Locality import Locality
from fgx.mathing.randoming import RandomGenerator, resolve_rng

_SUPPORTED_STATISTICS = {"mean", "median", "mode"}
_SUPPORTED_NN_DISTANCES = {"euclidean"}


@dataclass(frozen=True)
class ValidationConfiguration:
    """Immutable parameters required to execute one validation run.

    Args:
        base_configuration: Model-and-dataset configuration used for
            validation. Every feature column must be numeric, because the
            locality and the nearest-neighbor baseline compare whole rows.
        locality: Either a concrete :class:`Locality` over every feature
            column, or a callable receiving the fold-specific
            :class:`BaseConfiguration` and returning one.
        feature_configurations: Feature configurations to study in the run.
        k: Number of folds. Use ``-1`` for leave-one-out.
        statistic: Reduction label, one of ``"mean"``, ``"median"``, or
            ``"mode"``. ``"mode"`` is meant for discrete predictions: each
            distinct float value is its own candidate.
        nn_k_values: Tuple of neighbor counts for the nearest-neighbor baseline.
            Each value ``k`` produces a separate baseline using the ``k``
            closest training points (normalized euclidean distance).
        nn_distance: Distance metric for the nearest-neighbor baseline.
            Currently only ``"euclidean"`` is supported.
        shuffle: Shuffle the rows before splitting them into ``k`` folds, so
            ordered datasets do not give biased contiguous folds. Ignored for
            leave-one-out.
        rng: Random source of the shuffle: a
            :class:`~fgx.mathing.randoming.RandomGenerator`, an integer seed,
            or ``None`` for the library default generator. An integer seed
            gives the same folds every time the configuration runs.

    Raises:
        ValueError: If a value is out of range.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """

    base_configuration: BaseConfiguration
    locality: Locality | Callable[[BaseConfiguration], Locality]
    feature_configurations: list[FeatureConfiguration]
    k: int
    statistic: str
    nn_k_values: tuple[int, ...] = (1,)
    nn_distance: str = "euclidean"
    shuffle: bool = True
    rng: RandomGenerator | int | None = None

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

        _validate_folds_and_reductions(self)


def _validate_folds_and_reductions(configuration: ValidationConfiguration) -> None:
    """Validate the fold, statistic, baseline and shuffle fields.

    Args:
        configuration: Configuration to check.

    Raises:
        ValueError: If a value is out of range.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    if not isinstance(configuration.k, int) or isinstance(configuration.k, bool):
        raise ValueError("k must be an integer")
    if configuration.k == 0 or configuration.k < -1:
        raise ValueError("k must be -1 or a strictly positive integer")

    if configuration.statistic not in _SUPPORTED_STATISTICS:
        raise ValueError("statistic must be one of: mean, median, mode")

    nn_k_values = configuration.nn_k_values
    if (
        not isinstance(nn_k_values, tuple)
        or len(nn_k_values) == 0
        or not all(
            isinstance(kn, int) and not isinstance(kn, bool) and kn > 0 for kn in nn_k_values
        )
    ):
        raise ValueError("nn_k_values must be a non-empty tuple of positive integers")

    if configuration.nn_distance not in _SUPPORTED_NN_DISTANCES:
        raise ValueError(f"nn_distance must be one of: {', '.join(_SUPPORTED_NN_DISTANCES)}")

    if not isinstance(configuration.shuffle, bool):
        raise ValueError("shuffle must be a bool")
    if configuration.rng is not None and not isinstance(configuration.rng, RandomGenerator):
        resolve_rng(configuration.rng)
