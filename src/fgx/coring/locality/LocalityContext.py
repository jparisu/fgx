"""Locality context with registry and cached weight computations."""

from __future__ import annotations

from collections.abc import Sequence

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.locality.locality_utils import (
    default_localities,
    default_locality_aliases,
    reckon_locality_weights,
)
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes
from fgx.mathing.localiting.locality import Locality
from fgx.utilizing.decorating.cache import cache_method
from fgx.utilizing.structuring.GenericRegistry import GenericRegistry


class LocalityRegistry(GenericRegistry[Locality]):
    """Alias-aware registry of locality techniques."""

    def __init__(self) -> None:
        """Initialize registry with locality-specific name normalization.

        Returns:
            None
        """
        super().__init__(name_convention=self._locality_naming_convention)

    @staticmethod
    def _locality_naming_convention(name: str) -> str:
        """Normalize locality names preserving underscores.

        Args:
            name: Candidate locality name.

        Returns:
            str: Normalized locality name.
        """
        return name.strip().lower()


class LocalityContext:
    """Store locality techniques and lazily cache their grid weights.

    Args:
        configuration: Core configuration used to compute locality weights.
        register_default_localities: Whether to register builtin localities and aliases.
    """

    def __init__(self, configuration: CoreConfiguration, register_default_localities: bool = True) -> None:
        """Initialize the locality context.

        Args:
            configuration: Core configuration used to compute locality weights.
            register_default_localities: Whether to register builtin localities and aliases.

        Returns:
            None
        """
        self._configuration = configuration
        self._registry = LocalityRegistry()

        if register_default_localities:
            for name, locality in default_localities(configuration).items():
                self.register_locality(locality=locality, name=name)

            for alias, target in default_locality_aliases().items():
                if not self._registry.has(alias):
                    self._registry.register_alias(alias=alias, target_existing_alias=target)

    def get_configuration(self) -> CoreConfiguration:
        """Return backing core configuration.

        Returns:
            CoreConfiguration: Backing configuration.
        """
        return self._configuration

    def register_locality(
        self,
        locality: Locality,
        name: str,
        aliases: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Register a locality technique under a name and optional aliases.

        Args:
            locality: Locality implementation.
            name: Primary locality name.
            aliases: Optional additional names for the same locality.
            overwrite: Whether existing names can be overwritten.

        Returns:
            None
        """
        self._registry.register(obj=locality, name=name, aliases=aliases, overwrite=overwrite)
        self._clear_caches()

    def register_alias(self, alias: str, target: str, overwrite: bool = False) -> None:
        """Register an alias that points to an existing locality name.

        Args:
            alias: New alias to register.
            target: Existing name or alias this alias should point to.
            overwrite: Whether existing alias can be overwritten.

        Returns:
            None
        """
        self._registry.register_alias(alias=alias, target_existing_alias=target, overwrite=overwrite)
        self._clear_caches()

    def get_locality(self, locality_technique: str) -> Locality:
        """Retrieve a locality metric by name or alias.

        Args:
            locality_technique: Locality name or alias.

        Returns:
            Locality: Resolved locality object.

        Raises:
            KeyError: If the locality is not registered.
        """
        locality = self._registry.get(locality_technique)
        if locality is None:  # pragma: no cover - guarded by strict registry lookup
            raise KeyError(f"Unknown locality technique '{locality_technique}'.")
        return locality

    def localities(self) -> list[str]:
        """Return all known locality aliases.

        Returns:
            list[str]: Registered locality names and aliases.
        """
        return self._registry.list_aliases()

    @cache_method
    def get_locality_weights(self, locality_technique: str = "uniform") -> StackedHyperPlanes:
        """Return cached locality weights for a given technique.

        Args:
            locality_technique: Locality name or alias.

        Returns:
            StackedHyperPlanes: Locality weights per sample over the grid.
        """
        locality = self.get_locality(locality_technique)
        return self.get_locality_weights_for(locality)

    def get_locality_weights_for(self, locality: Locality) -> StackedHyperPlanes:
        """Return cached locality weights for a resolved locality object.

        Args:
            locality: Resolved locality object.

        Returns:
            StackedHyperPlanes: Locality weights per sample over the grid.
        """
        return self._get_locality_weights(locality)

    @cache_method
    def _get_locality_weights(self, locality: Locality) -> StackedHyperPlanes:
        """Compute and cache locality weights for a locality object.

        Args:
            locality: Resolved locality object.

        Returns:
            StackedHyperPlanes: Locality weights per sample over the grid.
        """
        return reckon_locality_weights(self._configuration, locality)

    def _clear_caches(self) -> None:
        """Clear locality weight caches after registry changes.

        Returns:
            None
        """
        clear_by_name = getattr(self.get_locality_weights, "cache_clear", None)
        clear_by_object = getattr(self._get_locality_weights, "cache_clear", None)
        if callable(clear_by_name):
            clear_by_name(self)
        if callable(clear_by_object):
            clear_by_object(self)
