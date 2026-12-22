"""Package-private helpers of :mod:`fgx.explaining.canvasing`: technique entries to layers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from fgx.explaining.layering import Layer
from fgx.utilizing.structuring import GenericRegistry

LayerEntry = str | tuple[str, Mapping[str, Any]] | Layer
"""A technique of a figure: a registry name, ``(name, params)``, or a :class:`Layer`."""


def is_layer_entry(value: object) -> bool:
    """Return whether ``value`` is one technique entry (not a list of them).

    Args:
        value: A technique entry or a sequence of them.

    Returns:
        ``True`` for a name, a ``(name, params)`` tuple or a :class:`Layer`.
    """
    return isinstance(value, str | tuple | Layer)


def resolve_layer(entry: object, registry: GenericRegistry[Layer]) -> tuple[str, Layer]:
    """Return the label and the layer of a technique entry.

    Args:
        entry: A registry name (or alias), a ``(name, params)`` pair whose
            params override the registered layer's, or a :class:`Layer`.
        registry: The registry the names are looked up in.

    Returns:
        ``(label, layer)``: the name as given (the layer's own label for a
        :class:`Layer`) and the layer to draw.

    Raises:
        TypeError: If ``entry`` has another type, or its params are not a
            mapping.
        ValueError: If a name is not registered, or a param is not a param of
            the layer.
    """
    if isinstance(entry, Layer):
        return entry.label(), entry
    if isinstance(entry, str):
        name, params = entry, None
    elif isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
        name, params = entry
    else:
        raise TypeError(
            "a technique must be a name, a (name, params) pair or a Layer, "
            f"got {entry!r}; give several techniques as a list"
        )
    if not registry.contains(name):
        known = ", ".join(sorted(registry.keys()))
        raise ValueError(f"unknown technique {name!r}; registered techniques: {known}")
    layer = registry.get(name)
    if params is not None:
        if not isinstance(params, Mapping):
            raise TypeError(f"params of technique {name!r} must be a dict, got {params!r}")
        layer = layer.with_params(params)
    return name, layer


def resolve_layers(
    techniques: LayerEntry | Sequence[LayerEntry], registry: GenericRegistry[Layer]
) -> list[tuple[str, Layer]]:
    """Return the label and the layer of every technique entry.

    Args:
        techniques: One technique entry, or a list of them (drawn in order).
        registry: The registry the names are looked up in.

    Returns:
        ``(label, layer)`` per entry, in order.

    Raises:
        TypeError: If an entry has another type.
        ValueError: If there is no entry, a name is not registered, or a param
            is unknown.
    """
    entries = [techniques] if is_layer_entry(techniques) else list(techniques)  # type: ignore[arg-type]
    if not entries:
        raise ValueError("techniques is empty; give at least one technique")
    return [resolve_layer(entry, registry) for entry in entries]
