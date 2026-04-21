"""Validation configuration collection and product constructor."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration
from fgx.coring.configuring.featuring.FeatureConfiguration import FeatureConfiguration
from fgx.mathing.localiting.Locality import Locality
from fgx.validating.ValidationConfiguration import ValidationConfiguration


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
    ) -> ValidationSuite:
        """Build a suite from combinatory parameter lists."""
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

        configurations = [
            ValidationConfiguration(
                base_configuration=base_configuration,
                locality=locality,
                feature_configurations=configuration_features,
                k=k,
                statistic=statistic,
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
