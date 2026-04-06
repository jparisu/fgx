#!/usr/bin/env python3
"""Locate the next unfinished markdown todo under devs/."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

UNCHECKED_BOX_RE = re.compile(r"^\s*[-*]\s+\[\s\]\s+(?P<text>.+?)\s*$")


@dataclass(frozen=True)
class TodoMatch:
    """Represent one unchecked markdown checkbox."""

    file_path: Path
    line_number: int
    text: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Find the first unchecked checkbox in a devs/ markdown file.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="Optional markdown file to inspect directly. If omitted, search devs/ recursively.",
    )
    parser.add_argument(
        "--root",
        default="devs",
        help="Root directory to search when no path is provided. Default: devs",
    )
    parser.add_argument(
        "--include-archives",
        action="store_true",
        help="Include devs/tasks/ files when searching recursively.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the match as JSON.",
    )
    return parser.parse_args()


def iter_markdown_files(root: Path, include_archives: bool) -> Iterable[Path]:
    """Yield candidate markdown files in deterministic order."""
    for path in sorted(root.rglob("*.md")):
        if not include_archives and "tasks" in path.parts and path.parts[:2] == ("devs", "tasks"):
            continue
        yield path


def find_first_unchecked(file_path: Path) -> TodoMatch | None:
    """Return the first unchecked checkbox in a file."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {file_path}")

    for line_number, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        match = UNCHECKED_BOX_RE.match(line)
        if match:
            return TodoMatch(
                file_path=file_path,
                line_number=line_number,
                text=match.group("text").strip(),
            )
    return None


def format_path(path: Path) -> str:
    """Return a repository-friendly path string."""
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


def emit_match(todo: TodoMatch, emit_json: bool) -> int:
    """Print a match and return a success code."""
    payload = {
        "file": format_path(todo.file_path),
        "line": todo.line_number,
        "task": todo.text,
    }
    if emit_json:
        print(json.dumps(payload))
    else:
        print(f"file: {payload['file']}")
        print(f"line: {payload['line']}")
        print(f"task: {payload['task']}")
    return 0


def main() -> int:
    """Run the todo discovery command."""
    args = parse_args()

    if args.path:
        match = find_first_unchecked(Path(args.path))
        if match is None:
            print(f"No unchecked tasks found in {args.path}", file=sys.stderr)
            return 1
        return emit_match(match, args.json)

    root = Path(args.root)
    if not root.is_dir():
        print(f"Search root not found: {root}", file=sys.stderr)
        return 1

    for file_path in iter_markdown_files(root, args.include_archives):
        match = find_first_unchecked(file_path)
        if match is not None:
            return emit_match(match, args.json)

    print(f"No unchecked tasks found under {root}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
