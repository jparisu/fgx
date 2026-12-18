"""Griffe extension: render the Sphinx roles of fgx docstrings as API links.

fgx docstrings use Sphinx roles such as ``:class:`~fgx.coring.FGXplanation``` or
``:meth:`Bandwidth.from_silverman```. mkdocstrings does not understand them, so
this extension rewrites each role, before the docstrings are parsed, into an
optional cross-reference: a link when the target is rendered in the API
reference, plain code otherwise. Names are resolved in the scope of the
documented object, like Python would resolve them in its module.

The extension is loaded by ``mkdocs.yml`` (mkdocstrings ``extensions`` option).
"""

from __future__ import annotations

import html
import re
from functools import partial
from typing import Any

import griffe

_ROLE = re.compile(
    r":(?:py:)?(?P<role>class|meth|func|mod|attr|data|exc|obj|const):`(?P<content>[^`]+)`"
)
_TITLED = re.compile(r"^(?P<title>.*?)\s*<(?P<target>[^<>]+)>$", re.DOTALL)
_CALLABLE_ROLES = ("meth", "func")


class SphinxRoles(griffe.Extension):
    """Rewrite Sphinx roles into mkdocs-autorefs optional cross-references."""

    def on_package(self, *, pkg: griffe.Module, loader: griffe.GriffeLoader, **kwargs: Any) -> None:
        """Rewrite the docstrings of every object of a loaded package.

        Args:
            pkg: The loaded package.
            loader: The loader, used to look objects up by path.
            **kwargs: Unused, for forward compatibility.
        """
        for obj in _walk(pkg):
            docstring = obj.docstring
            if docstring is None or ":" not in docstring.value:
                continue
            replace = partial(_replace, obj=obj, loader=loader)
            docstring.value = _ROLE.sub(replace, docstring.value)


def _walk(obj: griffe.Object) -> list[griffe.Object]:
    """Return ``obj`` and every object it defines (aliases are skipped)."""
    found = [obj]
    for member in obj.members.values():
        if member.is_alias:
            continue
        found.extend(_walk(member))  # type: ignore[arg-type]
    return found


def _replace(match: re.Match[str], obj: griffe.Object, loader: griffe.GriffeLoader) -> str:
    """Return the cross-reference HTML that replaces one role."""
    role = match["role"]
    content = " ".join(match["content"].split())
    titled = _TITLED.match(content)
    if titled is not None:
        title, target = titled["title"], titled["target"].strip()
    else:
        target = content
        title = ""
    short = target.startswith("~")
    target = target.lstrip("~").removesuffix("()")
    if not title:
        title = target.rsplit(".", 1)[-1] if short else target
        if role in _CALLABLE_ROLES:
            title = f"{title}()"
    code = f"<code>{html.escape(title)}</code>"
    path = _resolve(target, role, obj, loader)
    if path is None:
        return code
    return f'<autoref identifier="{html.escape(path)}" optional>{code}</autoref>'


def _resolve(target: str, role: str, obj: griffe.Object, loader: griffe.GriffeLoader) -> str | None:
    """Return the full path of ``target`` seen from ``obj``, or ``None``."""
    first, _, rest = target.partition(".")
    if first == obj.package.name:
        path = target
    else:
        try:
            path = obj.resolve(first)
        except griffe.NameResolutionError:
            return None
        if rest:
            path = f"{path}.{rest}"
    return _class_inside_module(path, role, loader)


def _class_inside_module(path: str, role: str, loader: griffe.GriffeLoader) -> str:
    """Map a module path to the object it is named after.

    fgx keeps one class per file with the class name, so ``fgx.coring.FGXplanation``
    is both a module and the usual way to name the class inside it.
    """
    if role == "mod":
        return path
    try:
        found = loader.modules_collection[path]
    except (KeyError, griffe.AliasResolutionError, griffe.CyclicAliasError):
        return path
    try:
        is_module = found.is_module
    except (griffe.AliasResolutionError, griffe.CyclicAliasError):
        return path
    name = path.rsplit(".", 1)[-1]
    if is_module and name in found.members:
        return f"{path}.{name}"
    return path
