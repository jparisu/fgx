"""MkDocs hooks of the fgx documentation (loaded by ``mkdocs.yml``).

fgx keeps one class per module with the class name, so the full path of a class
repeats it (``fgx.mathing.dataholding.HyperPlane.HyperPlane``), and packages
re-export their classes (``fgx.mathing.dataholding.HyperPlane``,
``fgx.visualizing.LineParameter``). Type annotations and docstrings use any of
these paths, but the API reference renders each object under one of them.

This hook registers every other public path of each rendered object, and of its
members, as a secondary anchor, so links written with any path resolve to the
object instead of staying plain text.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from functools import cache
from typing import Any

from mkdocs.config.defaults import MkDocsConfig
from mkdocs.structure.pages import Page

_API_ID = re.compile(r'id="(?P<identifier>fgx(?:\.[A-Za-z_][A-Za-z0-9_]*)+)"')


def on_page_content(html: str, *, page: Page, config: MkDocsConfig, **kwargs: Any) -> str:
    """Register the other public paths of each API object rendered on the page.

    Args:
        html: Rendered page content.
        page: The page being rendered.
        config: The MkDocs configuration.
        **kwargs: Unused, for forward compatibility.

    Returns:
        The page content, unchanged.
    """
    autorefs = config.plugins.get("autorefs")
    if autorefs is None:
        return html
    for match in _API_ID.finditer(html):
        identifier = match["identifier"]
        for alias in _aliases(identifier):
            autorefs.register_anchor(page, alias, identifier, primary=False)  # type: ignore[attr-defined]
    return html


def _aliases(identifier: str) -> set[str]:
    """Return the other public paths of the object (or member) named ``identifier``."""
    aliases = {_collapse_repeated_names(identifier)}
    parts = identifier.split(".")
    for size in range(len(parts), 0, -1):
        group = _public_paths().get(".".join(parts[:size]))
        if group is not None:
            suffix = parts[size:]
            aliases.update(".".join([path, *suffix]) for path in group)
            break
    aliases.discard(identifier)
    return aliases


def _collapse_repeated_names(identifier: str) -> str:
    """Return ``identifier`` with each ``Name.Name`` pair reduced to ``Name``."""
    parts = identifier.split(".")
    collapsed = [parts[0]]
    for part in parts[1:]:
        if part != collapsed[-1]:
            collapsed.append(part)
    return ".".join(collapsed)


@cache
def _public_paths() -> dict[str, frozenset[str]]:
    """Map each path of an exported fgx class or function to all its paths.

    The paths of an object are its definition path (``module.qualname``) and
    ``package.name`` for every fgx package that lists it in ``__all__``.
    """
    try:
        import fgx
    except ImportError:  # the documentation is built without fgx installed
        return {}
    packages = ["fgx"] + [
        module_info.name
        for module_info in pkgutil.walk_packages(fgx.__path__, "fgx.", onerror=lambda _: None)
        if module_info.ispkg
    ]
    groups: dict[int, set[str]] = {}
    for package_name in packages:
        try:
            package = importlib.import_module(package_name)
        except Exception:  # an optional dependency is missing: skip the package
            continue
        for name in getattr(package, "__all__", ()):
            target = getattr(package, name, None)
            if not (inspect.isclass(target) or inspect.isfunction(target)):
                continue
            paths = groups.setdefault(id(target), set())
            paths.add(f"{target.__module__}.{target.__qualname__}")
            paths.add(f"{package_name}.{name}")
    mapping: dict[str, frozenset[str]] = {}
    for paths in groups.values():
        group = frozenset(paths)
        for path in paths:
            mapping[path] = group
    return mapping
