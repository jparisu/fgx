"""Validation configuration collection and product constructor."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product

from fgx._validating.ValidationConfiguration import ValidationConfiguration
from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.mathing.localiting.Locality import Locality
from fgx.mathing.randoming import RandomGenerator, resolve_rng


@dataclass(frozen=True)
class ValidationSuite:
    """Iterable suite of validation configurations.

    The primary constructor is :meth:`from_product`, which builds the
    cartesian product of all provided parameter lists and yields one
    :class:`ValidationConfiguration` per combination.

    Iteration order is deterministic and follows ``itertools.product`` order.
    The suite length equals the product of all parameter-list lengths.
    """

    _configurations: list[ValidationConfiguration]

    @classmethod
    def from_product(
        cls,
        base_configurations: list[BaseConfiguration],
        localities: list[Locality | Callable[[BaseConfiguration], Locality]],
        feature_configurations: list[list[FeatureConfiguration]],
        ks: list[int],
        statistics: list[str],
        *,
        shuffle: bool = True,
        rng: RandomGenerator | int | None = None,
    ) -> ValidationSuite:
        """Build a suite from combinatory parameter lists.

        Every configuration of the suite gets the same fold seed, so
        configurations that share a dataset and ``k`` are validated on the
        same folds and their reports are directly comparable.

        Args:
            base_configurations: Model-and-dataset configurations.
            localities: Localities or locality factories to compare.
            feature_configurations: Studied feature sets.
            ks: Fold counts (``-1`` for leave-one-out).
            statistics: Reductions (``"mean"``, ``"median"``, ``"mode"``).
            shuffle: Shuffle the rows before the k-fold split.
            rng: Random source of the shared fold seed: a
                :class:`~fgx.mathing.randoming.RandomGenerator`, an integer
                seed (used as the fold seed), or ``None`` for the library
                default generator.

        Returns:
            The suite.

        Raises:
            ValueError: If a list is empty or a combination is invalid.
            TypeError: If ``rng`` is not a RandomGenerator, an integer or
                ``None``.
        """
        if len(base_configurations) == 0:
            raise ValueError("base_configurations must not be empty")
        if len(localities) == 0:
            raise ValueError("localities must not be empty")
        if len(feature_configurations) == 0:
            raise ValueError("feature_configurations must not be empty")
        if len(ks) == 0:
            raise ValueError("ks must not be empty")
        if len(statistics) == 0:
            raise ValueError("statistics must not be empty")

        fold_seed = _fold_seed(rng) if shuffle and any(k != -1 for k in ks) else None

        configurations = [
            ValidationConfiguration(
                base_configuration=base_configuration,
                locality=locality,
                feature_configurations=configuration_features,
                k=k,
                statistic=statistic,
                shuffle=shuffle,
                rng=fold_seed,
            )
            for (
                base_configuration,
                locality,
                configuration_features,
                k,
                statistic,
            ) in product(
                base_configurations,
                localities,
                feature_configurations,
                ks,
                statistics,
            )
        ]

        return cls(_configurations=configurations)

    def __iter__(self) -> Iterator[ValidationConfiguration]:
        """Iterate over configured validation configurations."""
        return iter(self._configurations)

    def __len__(self) -> int:
        """Return the number of validation configurations."""
        return len(self._configurations)


def _fold_seed(rng: RandomGenerator | int | None) -> int:
    """Return the integer fold seed shared by every configuration of a suite.

    Args:
        rng: ``None``, an integer seed or a generator.

    Returns:
        ``rng`` itself when it is an integer seed, otherwise a seed drawn from
        the resolved generator.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
        ValueError: If ``rng`` is a negative integer.
    """
    generator = resolve_rng(rng)
    if rng is None or isinstance(rng, RandomGenerator):
        return generator.derive_seed()
    return generator.seed
