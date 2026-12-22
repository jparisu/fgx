"""Base class that makes every class inheriting from it a singleton."""

from __future__ import annotations

from threading import RLock
from typing import Any, Self, TypeVar, cast

_T = TypeVar("_T")

# One instance per singleton class, shared by every caller of the process.
_INSTANCES: dict[type, object] = {}
# Re-entrant, so a singleton may build another singleton in its __init__.
_LOCK = RLock()


class _SingletonMeta(type):
    """Metaclass that builds one instance per class and returns it on every call."""

    def __call__(cls: type[_T], *args: Any, **kwargs: Any) -> _T:
        """Return the instance of ``cls``, building it on the first call.

        Raises:
            TypeError: If ``cls`` is :class:`GenericSingleton` itself, or any
                argument is given.
        """
        if cls is GenericSingleton:
            raise TypeError("GenericSingleton is a base class: inherit from it")
        if args or kwargs:
            raise TypeError(f"{cls.__name__} is a singleton and takes no arguments")
        instance = _INSTANCES.get(cls)
        if instance is None:
            with _LOCK:
                instance = _INSTANCES.get(cls)
                if instance is None:
                    instance = type.__call__(cls)
                    _INSTANCES[cls] = instance
        return cast(_T, instance)


class GenericSingleton(metaclass=_SingletonMeta):
    """Base class that makes any class inheriting from it a singleton.

    A class ``A`` that inherits from ``GenericSingleton`` has one instance per
    process: the first call ``A()`` builds it and every later call returns the
    same object, so its state is shared by every caller. Each subclass has its
    own instance (a subclass of ``A`` is a different singleton). The instance
    is built without arguments, so ``A.__init__`` must work without them; set
    its state afterwards through its methods. Building it is thread safe.

    Examples:
        >>> class Counter(GenericSingleton):
        ...     def __init__(self) -> None:
        ...         self.count = 0
        >>> Counter().count += 1
        >>> Counter().count
        1
        >>> Counter() is Counter.get_instance()
        True
        >>> Counter.reset_instance()
    """

    @classmethod
    def get_instance(cls) -> Self:
        """Return the instance of this class, building it on the first call.

        Returns:
            The same object as ``cls()``.

        Raises:
            TypeError: If called on :class:`GenericSingleton` itself.
        """
        return cls()

    @classmethod
    def reset_instance(cls) -> None:
        """Discard the instance of this class.

        The next call builds a fresh instance. Objects that still hold the old
        instance keep it. Intended for tests; it does nothing when no instance
        exists.
        """
        with _LOCK:
            _INSTANCES.pop(cls, None)
