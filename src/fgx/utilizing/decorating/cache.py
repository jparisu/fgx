"""
Useful decorators for various purposes.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, TypeVar, cast

from fgx.utilizing.types import is_hashable

F = TypeVar("F", bound=Callable[..., Any])


def cache_method(func: F) -> F:
    """
    Per-instance memoization for instance methods.

    For those calls with and without keywords, the cache key differs.

    Implementation Note:
        Works best when arguments are hashable. If not, we fall back to a stringified key (slower but safe).
    """
    cache_attr = f"__cache_{func.__name__}"

    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        # get/create this method's cache for THIS instance
        cache = cast(dict[Any, Any], self.__dict__.setdefault(cache_attr, {}))

        key: Any = None
        # build a key: (args, sorted kwargs) — common, fast path
        if kwargs:
            key = (args, tuple(sorted(kwargs.items())))
        else:
            key = (args, None)

        # Check if hashable
        if not is_hashable(key):
            # unhashable in args/kwargs: fall back to a stable string key
            key = repr((args, sorted(kwargs.items())))

        # Lookup in cache
        if key in cache:
            return cache[key]

        # Not found: compute and store
        result = func(self, *args, **kwargs)
        cache[key] = result
        return result

    # expose a way to clear just this method's cache on an instance
    def cache_clear(inst: Any) -> None:
        inst.__dict__.get(cache_attr, {}).clear()

    # Set the cache_clear method on the wrapper
    wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]

    return cast(F, wrapper)
