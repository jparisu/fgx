"""Singleton wrapper providing managed global access to a GenericRegistry."""

from __future__ import annotations

from typing import Generic, TypeVar

from fgx.utilizing.structuring.GenericRegistry import GenericRegistry

T = TypeVar("T")


class GenericSingleton(Generic[T]):
    """Manages a single :class:`GenericRegistry` instance for a given element type.

    The registry is created lazily on the first call to :meth:`get_instance`.
    Every subsequent call returns the same object. Call :meth:`reset` to
    discard the instance and force creation of a fresh registry on the next
    access.

    Args:
        element_type: The Python class passed through to the internal registry.
            Raises :exc:`TypeError` if not a type.
    """

    def __init__(self, element_type: type[T]) -> None:
        if not isinstance(element_type, type):
            raise TypeError(f"element_type must be a type, got {type(element_type)!r}")
        self._element_type: type[T] = element_type
        self._instance: GenericRegistry[T] | None = None

    def get_instance(self) -> GenericRegistry[T]:
        """Return the singleton registry, creating it on the first call.

        Returns:
            The shared :class:`GenericRegistry` instance for this element type.
        """
        if self._instance is None:
            self._instance = GenericRegistry(self._element_type)
        return self._instance

    def __call__(self) -> GenericRegistry[T]:
        """Alias for :meth:`get_instance`."""
        return self.get_instance()

    def reset(self) -> None:
        """Discard the current registry instance.

        The next call to :meth:`get_instance` will create a fresh registry.
        Intended for test teardown; avoid in production code.
        """
        self._instance = None
