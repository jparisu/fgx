"""Write ``devs/documentation/data/imports.js``: the import graph of ``src/fgx``.

Every source file is a node. An edge goes from a file to each fgx file it imports,
with the imported names; names imported from a package ``__init__`` resolve to the
file that defines them. Imports under ``if TYPE_CHECKING:`` are marked as type-only,
and an imported class used as a base class is marked as extended. Third-party imports
are kept by their top-level name; the standard library is left out. The first
paragraph of each docstring (module, class of a class file, package ``__init__``)
is kept as the description, the whole docstring of each class (prose and sections,
examples left out) as its long description, and the public API of each file (classes, methods,
functions, with short signatures) is listed for the API tables. The PlantUML
diagrams of ``devs/documentation/diagrams`` are listed with the part they show.

Run from the repository root after code changes (``make devdocs-data``):

    python devs/documentation/tools/build_imports.py
"""

from __future__ import annotations

import ast
import datetime
import json
import re
import sys
from pathlib import Path

SRC = Path("src")
OUTPUT = Path("devs/documentation/data/imports.js")
DIAGRAMS = Path("devs/documentation/diagrams")


def module_file(module: str) -> Path | None:
    """Return the file of a dotted fgx module name, or ``None``."""
    base = SRC.joinpath(*module.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def package_of(path: Path) -> str:
    """Return the dotted package that contains ``path``."""
    parts = path.relative_to(SRC).with_suffix("").parts
    return ".".join(parts[:-1])


def absolute(node: ast.ImportFrom, path: Path) -> str:
    """Return the absolute module name of a (maybe relative) ``from`` import."""
    if node.level == 0:
        return node.module or ""
    package = package_of(path).split(".")
    base = package[: len(package) - node.level + 1]
    return ".".join(base + ([node.module] if node.module else []))


def is_type_checking(test: ast.expr) -> bool:
    """True for the test of ``if TYPE_CHECKING:``."""
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def walk_imports(tree: ast.Module):
    """Yield ``(node, type_only)`` for every import statement of a module."""

    def visit(node: ast.AST, type_only: bool):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node, type_only
            return
        if isinstance(node, ast.If) and is_type_checking(node.test):
            for child in node.body:
                yield from visit(child, True)
            for child in node.orelse:
                yield from visit(child, type_only)
            return
        for child in ast.iter_child_nodes(node):
            yield from visit(child, type_only)

    yield from visit(tree, False)


def reexports(init: Path, cache: dict[Path, dict[str, Path]]) -> dict[str, Path]:
    """Map each name an ``__init__.py`` imports to the file that defines it."""
    if init in cache:
        return cache[init]
    cache[init] = {}
    names: dict[str, Path] = {}
    for node, _ in walk_imports(ast.parse(init.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            module = absolute(node, init)
            if not module.startswith("fgx"):
                continue
            for alias in node.names:
                target = resolve(module, alias.name, cache)
                if target is not None:
                    names[alias.asname or alias.name] = target
    cache[init] = names
    return names


def resolve(module: str, name: str | None, cache: dict[Path, dict[str, Path]]) -> Path | None:
    """Return the file that ``from module import name`` reads."""
    if name is not None:
        submodule = module_file(f"{module}.{name}")
        if submodule is not None:
            return submodule
    target = module_file(module)
    if target is None or name is None or target.name != "__init__.py":
        return target
    return reexports(target, cache).get(name, target)


def first_paragraph(text: str | None) -> str:
    """Return the first paragraph of a docstring, on one line."""
    if not text:
        return ""
    return " ".join(text.strip().split("\n\n")[0].split())


def description(path: Path, tree: ast.Module) -> str:
    """Docstring of the class named like the file, else of the module."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == path.stem:
            return first_paragraph(ast.get_docstring(node)) or first_paragraph(
                ast.get_docstring(tree)
            )
    return first_paragraph(ast.get_docstring(tree))


# Docstring sections shown on the pages, by their Google-style header; examples are left out.
SECTIONS = {
    "Args": "Arguments",
    "Arguments": "Arguments",
    "Attributes": "Attributes",
    "Raises": "Raises",
    "Returns": "Returns",
    "Note": "Note",
    "Notes": "Note",
    "Warning": "Warning",
    "References": "References",
}
SKIPPED = {"Example", "Examples"}
ENTRY = re.compile(r"^(\*{0,2}[\w.]+)(?:\s*\(([^)]*)\))?\s*:\s*(.*)$")


def class_docstring(path: Path, tree: ast.Module) -> str | None:
    """Docstring of the class named like the file, if the file has one."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == path.stem:
            return ast.get_docstring(node)
    return None


def indented_block(lines: list[str], start: int) -> tuple[list[str], int]:
    """The indented lines from ``start`` (blank lines inside included), and where they end."""
    end = start
    while end < len(lines) and (not lines[end].strip() or lines[end].startswith(" ")):
        end += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    block = lines[start:end]
    margin = min(len(line) - len(line.lstrip()) for line in block if line.strip())
    return [line[margin:] for line in block], end


def list_items(lines: list[str], start: int) -> tuple[list[str], int]:
    """A ``- item`` list from ``start``, continuation lines joined, and where it ends."""
    items: list[str] = []
    end = start
    while end < len(lines) and lines[end].strip():
        line = lines[end]
        if line.startswith("- "):
            items.append(line[2:].strip())
        elif line.startswith(" ") and items:
            items[-1] += " " + line.strip()
        else:
            break
        end += 1
    return items, end


def prose_blocks(lines: list[str]) -> list[dict]:
    """Paragraphs, ``- `` lists and code blocks (after ``::``) of a run of docstring lines."""
    blocks: list[dict] = []
    paragraph: list[str] = []
    index = 0

    def flush() -> None:
        if paragraph:
            blocks.append({"p": " ".join(paragraph)})
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        if not line.strip():
            flush()
            index += 1
        elif line.startswith("- ") and not paragraph:
            items, index = list_items(lines, index)
            blocks.append({"list": items})
        elif line.startswith(" ") and (paragraph or blocks):
            flush()
            block, index = indented_block(lines, index)
            literal = blocks and "p" in blocks[-1] and blocks[-1]["p"].endswith("::")
            if literal:
                blocks[-1]["p"] = blocks[-1]["p"][:-1]
            blocks.append({"code": "\n".join(block)})
        else:
            paragraph.append(line.strip())
            index += 1
    flush()
    return blocks


def section_entries(lines: list[str]) -> list[list[str]]:
    """``name (type): text`` entries of an Args, Attributes or Raises section."""
    entries: list[list[str]] = []
    for line in lines:
        match = ENTRY.match(line) if not line.startswith(" ") else None
        if match:
            entries.append([match[1], match[2] or "", match[3].strip()])
        elif entries and line.strip():
            entries[-1][2] = (entries[-1][2] + " " + line.strip()).strip()
    return entries


def docstring_parts(text: str | None) -> dict | None:
    """The prose and the sections of a class docstring, examples left out."""
    if not text:
        return None
    prose: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    current = prose
    for line in text.splitlines():
        header = line.strip()[:-1] if line.endswith(":") and not line.startswith(" ") else ""
        if header in SECTIONS or header in SKIPPED:
            current = []
            sections.append((header, current))
        elif line.strip() and not line.startswith(" ") and current is not prose:
            current = prose
            current.append(line)
        else:
            current.append(line)
    parts: list[dict] = []
    for header, lines in sections:
        if header in SKIPPED or not any(line.strip() for line in lines):
            continue
        body, _ = indented_block(lines, next(i for i, line in enumerate(lines) if line.strip()))
        title = SECTIONS[header]
        if title in ("Arguments", "Attributes", "Raises"):
            parts.append({"title": title, "items": section_entries(body)})
        else:
            parts.append({"title": title, "blocks": prose_blocks(body)})
    return {"blocks": prose_blocks(prose), "sections": parts}


def base_names(tree: ast.Module) -> set[str]:
    """Names used as base classes in the module."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if isinstance(base, ast.Name):
                    names.add(base.id)
                elif isinstance(base, ast.Attribute):
                    names.add(base.attr)
    return names


SPECIAL = {"__init__", "__call__", "__getitem__", "__iter__", "__len__", "__contains__"}


def short(text: str, limit: int = 28) -> str:
    """Shorten a piece of code for a signature."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def signature(function: ast.FunctionDef | ast.AsyncFunctionDef, method: bool) -> str:
    """Return ``(a, b=1, *, c) → Type`` for a function or method."""
    args = function.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    parts = []
    for index, (arg, default) in enumerate(zip(positional, defaults, strict=True)):
        if method and index == 0 and arg.arg in ("self", "cls"):
            continue
        parts.append(
            arg.arg + (f"={short(ast.unparse(default), 16)}" if default is not None else "")
        )
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        parts.append(
            arg.arg + (f"={short(ast.unparse(default), 16)}" if default is not None else "")
        )
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    returns = f" → {short(ast.unparse(function.returns))}" if function.returns else ""
    return f"({', '.join(parts)}){returns}"


def first_line(node: ast.AST) -> str:
    """First sentence of a docstring."""
    text = first_paragraph(ast.get_docstring(node))  # type: ignore[arg-type]
    cut = text.find(". ")
    return text if cut < 0 else text[: cut + 1]


def method_kind(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Return property, classmethod, staticmethod or method, from the decorators."""
    names = {
        d.id if isinstance(d, ast.Name) else getattr(d, "attr", "") for d in function.decorator_list
    }
    if "property" in names:
        return "property"
    if "classmethod" in names:
        return "classmethod"
    if "staticmethod" in names:
        return "staticmethod"
    return "method"


def api(path: Path, tree: ast.Module) -> dict:
    """The public API of a file: its class (bases, members), or its functions and classes."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == path.stem:
            members = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not item.name.startswith("_") or item.name in SPECIAL
                ):
                    if any(getattr(d, "attr", "") == "setter" for d in item.decorator_list):
                        continue
                    members.append(
                        {
                            "name": item.name,
                            "sig": signature(item, True),
                            "doc": first_line(item),
                            "kind": method_kind(item),
                        }
                    )
            bases = [ast.unparse(base) for base in node.bases]
            return {"kind": "class", "bases": bases, "members": members}
    members = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith(
            "_"
        ):
            members.append(
                {
                    "name": node.name,
                    "sig": signature(node, False),
                    "doc": first_line(node),
                    "kind": "function",
                }
            )
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            members.append({"name": node.name, "sig": "", "doc": first_line(node), "kind": "class"})
    return {"kind": "module", "bases": [], "members": members}


STDLIB = set(sys.stdlib_module_names) | {"__future__"}


def imported(
    node: ast.Import | ast.ImportFrom, path: Path, cache: dict[Path, dict[str, Path]]
) -> tuple[list[tuple[Path | None, str | None, str]], set[str]]:
    """The fgx files one import statement reads, and the third-party packages it names.

    Returns:
        ``(target file, imported name, local name)`` for each fgx import, and the
        top-level names of the third-party packages.
    """
    found: list[tuple[Path | None, str | None, str]] = []
    packages: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root == "fgx":
                found.append((module_file(alias.name), None, alias.asname or alias.name))
            elif root not in STDLIB:
                packages.add(root)
        return found, packages
    module = absolute(node, path)
    root = module.split(".")[0]
    if root == "fgx":
        for alias in node.names:
            target = resolve(module, alias.name, cache)
            found.append((target, alias.name, alias.asname or alias.name))
    elif root and root not in STDLIB:
        packages.add(root)
    return found, packages


def file_record(path: Path, tree: ast.Module, cache: dict[Path, dict[str, Path]]) -> dict:
    """Everything the pages need about one source file."""
    bases = base_names(tree)
    links: dict[str, dict] = {}
    packages: set[str] = set()
    for node, type_only in walk_imports(tree):
        found, names = imported(node, path, cache)
        packages |= names
        for target, name, local in found:
            if target is None or target == path:
                continue
            key = str(target.relative_to(SRC))
            empty = {"to": key, "names": [], "typed": True, "extends": False}
            link = links.setdefault(key, empty)
            if name and name not in link["names"]:
                link["names"].append(name)
            link["typed"] = link["typed"] and type_only
            link["extends"] = link["extends"] or local in bases
    about = docstring_parts(class_docstring(path, tree))
    return {
        "path": str(path.relative_to(SRC)),
        "lines": sum(1 for _ in path.open(encoding="utf-8")),
        "doc": description(path, tree),
        **({"about": about} if about else {}),
        **api(path, tree),
        "links": sorted(links.values(), key=lambda link: link["to"]),
        "packages": sorted(packages),
    }


def diagram_records() -> list[dict]:
    """Every PlantUML diagram: its title, its kind, its SVG and the part of the code it shows.

    The folder of a diagram mirrors ``src``, so ``diagrams/fgx/mathing/x.puml`` shows
    ``fgx/mathing``. PlantUML names the SVG after ``@startuml <name>`` when there is one.
    """
    records = []
    for path in sorted(DIAGRAMS.rglob("*.puml")):
        text = path.read_text(encoding="utf-8")
        start = re.search(r"^@startuml[ \t]+(\S+)", text, re.M)
        title = re.search(r"^\s*title[ \t]+(.+)$", text, re.M)
        sequence = re.search(r"^\s*(participant|actor|activate)\b", text, re.M)
        relative = path.relative_to(DIAGRAMS)
        name = start.group(1) if start else path.stem
        records.append(
            {
                "source": str(path),
                "svg": str(Path("diagrams") / relative.parent / f"{name}.svg"),
                "title": title.group(1).strip() if title else path.stem,
                "kind": "sequence" if sequence else "class",
                "node": str(relative.parent),
            }
        )
    return records


def main() -> None:
    """Read every file of ``src/fgx`` and write the data of the pages."""
    cache: dict[Path, dict[str, Path]] = {}
    records = []
    packages_doc: dict[str, str] = {}
    for path in sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if path.name == "__init__.py":
            # Re-exports only; imports through them resolve to the defining file.
            doc = first_paragraph(ast.get_docstring(tree))
            packages_doc[str(path.parent.relative_to(SRC))] = doc
        else:
            records.append(file_record(path, tree, cache))
    data = {
        "generated": datetime.date.today().strftime("%d/%m/%Y"),
        "packages": packages_doc,
        "files": records,
        "diagrams": diagram_records(),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        '"use strict";\n\n'
        "/* Generated by devs/documentation/tools/build_imports.py. Do not edit. */\n"
        f"FGX.imports = {json.dumps(data, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    diagrams = len(data["diagrams"])
    print(f"{OUTPUT}: {len(records)} files, {len(packages_doc)} packages, {diagrams} diagrams")


if __name__ == "__main__":
    main()
