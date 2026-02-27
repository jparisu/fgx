"""Type-related utility helpers."""

from collections.abc import Hashable


def is_hashable(obj: object) -> bool:
    """Return whether an object can be hashed."""

    # Check if it is an instance of Hashable
    if not isinstance(obj, Hashable):
        return False

    # If it is a container, check if all elements are hashable
    if isinstance(obj, (tuple, frozenset)):
        return all(is_hashable(item) for item in obj)

    return True
