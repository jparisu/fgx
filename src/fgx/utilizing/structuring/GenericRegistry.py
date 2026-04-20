"""Typed, alias-aware name-to-object registry."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar

T = TypeVar("T")

_SENTINEL: object = object()


class GenericRegistry(Generic[T]):
    """A typed registry that maps string keys to objects of a fixed element type.

    Each entry has a canonical key and zero or more aliases. Lookups resolve
    through both canonical keys and aliases. A class-level default can be set
    so that :meth:`get` falls back to it on a miss instead of raising.

    Args:
        element_type: The Python class that every registered value must be an
            instance of. Raises :exc:`TypeError` if not a type.
    """

    def __init__(self, element_type: type[T]) -> None:
        if not isinstance(element_type, type):
            raise TypeError(f"element_type must be a type, got {type(element_type)!r}")
        self._element_type: type[T] = element_type
        self._entries: dict[str, T] = {}
        self._alias_to_key: dict[str, str] = {}
        self._key_to_aliases: dict[str, list[str]] = {}
        self._default_value: T | None = None
        self._has_default: bool = False

    # ------------------------------------------------------------------
    # Core registry operations
    # ------------------------------------------------------------------

    def register(self, key: str, value: T, aliases: Iterable[str] = ()) -> None:
        """Register *value* under the canonical name *key*.

        Args:
            key: Canonical name for the entry.
            value: Object to register; must be an instance of *element_type*.
            aliases: Optional secondary names pointing to the same entry.

        Raises:
            TypeError: If *value* is not an instance of *element_type*.
            KeyError: If *key* or any alias is already registered.
        """
        if not isinstance(value, self._element_type):
            raise TypeError(
                f"Expected instance of {self._element_type.__name__!r}, "
                f"got {type(value).__name__!r}"
            )
        alias_list = list(aliases)
        all_new = [key] + alias_list
        for name in all_new:
            if name in self._entries or name in self._alias_to_key:
                raise KeyError(f"Key or alias {name!r} is already registered")
        self._entries[key] = value
        self._key_to_aliases[key] = []
        for alias in alias_list:
            self._alias_to_key[alias] = key
            self._key_to_aliases[key].append(alias)

    def remove(self, key: str) -> None:
        """Delete the entry identified by *key* and all its aliases.

        Args:
            key: Canonical name or alias of the entry to remove.

        Raises:
            KeyError: If *key* is not found.
        """
        canonical = self._resolve_canonical(key)
        for alias in self._key_to_aliases.pop(canonical):
            del self._alias_to_key[alias]
        del self._entries[canonical]

    def get(self, key: str, default: object = _SENTINEL) -> T:
        """Return the value for *key*, resolving canonical names and aliases.

        Resolution order when *key* is not found:
        1. Per-call *default* if provided.
        2. Class-level default set via :meth:`set_default`.
        3. :exc:`KeyError`.

        Args:
            key: Canonical name or alias to look up.
            default: Value to return on a miss. Overrides the class-level default.

        Raises:
            KeyError: If *key* is not found and no default is available.
        """
        if key in self._entries:
            return self._entries[key]
        if key in self._alias_to_key:
            return self._entries[self._alias_to_key[key]]
        if default is not _SENTINEL:
            return default  # type: ignore[return-value]
        if self._has_default:
            return self._default_value  # type: ignore[return-value]
        raise KeyError(key)

    def set_default(self, key: str, value: T) -> None:
        """Register *value* under *key* and mark it as the class-level fallback.

        Follows the same rules as :meth:`register`. Replaces any previously set
        class-level default.

        Args:
            key: Canonical name for the default entry.
            value: Default value; must be an instance of *element_type*.

        Raises:
            TypeError: If *value* is not an instance of *element_type*.
            KeyError: If *key* is already registered.
        """
        self.register(key, value)
        self._default_value = value
        self._has_default = True

    def add_alias(self, key: str, alias: str) -> None:
        """Bind *alias* to the existing entry identified by *key*.

        Args:
            key: Canonical name or alias of the target entry.
            alias: New secondary name to bind.

        Raises:
            KeyError: If *key* is not found, or *alias* is already taken.
        """
        canonical = self._resolve_canonical(key)
        if alias in self._entries or alias in self._alias_to_key:
            raise KeyError(f"Alias {alias!r} is already registered")
        self._alias_to_key[alias] = canonical
        self._key_to_aliases[canonical].append(alias)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def contains(self, key: str) -> bool:
        """Return ``True`` if *key* matches a canonical name or alias."""
        return key in self._entries or key in self._alias_to_key

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self.contains(key)

    def __len__(self) -> int:
        """Return the number of registered canonical entries."""
        return len(self._entries)

    def __getitem__(self, key: str) -> T:
        """Return the value for *key*; equivalent to ``get(key)`` with no default."""
        return self.get(key)

    def __iter__(self) -> Iterator[str]:
        """Iterate over canonical keys in insertion order."""
        return iter(self._entries)

    def keys(self) -> tuple[str, ...]:
        """Return canonical keys in insertion order."""
        return tuple(self._entries)

    def values(self) -> tuple[T, ...]:
        """Return registered values in canonical key order."""
        return tuple(self._entries.values())

    def aliases(self, key: str) -> tuple[str, ...]:
        """Return all aliases bound to the canonical entry for *key*.

        Args:
            key: Canonical name of the entry.

        Raises:
            KeyError: If *key* is not a known canonical name.
        """
        if key not in self._key_to_aliases:
            raise KeyError(key)
        return tuple(self._key_to_aliases[key])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_canonical(self, key: str) -> str:
        if key in self._entries:
            return key
        if key in self._alias_to_key:
            return self._alias_to_key[key]
        raise KeyError(key)
