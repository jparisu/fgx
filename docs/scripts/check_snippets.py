"""Run every Python code block of the documentation and report the failures.

Each Markdown page under ``docs/`` runs in its own Python process, inside a fresh
temporary working directory, with ``MPLBACKEND=Agg``. The blocks of a page run in
order and share one namespace, so a block may use the names defined by the
blocks above it. Files included with ``--8<-- "FILE"`` are expanded first.

A block is skipped only when the line just above its opening fence is the HTML
comment ``<!-- skip-check -->``.

Usage, from the repository root::

    python docs/scripts/check_snippets.py                 # every page
    python docs/scripts/check_snippets.py docs/quickstart.md
    python docs/scripts/check_snippets.py --jobs 4 --timeout 900

The exit code is 0 when every block passes and 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
SKIP_MARKER = "<!-- skip-check -->"
PYTHON_LANGUAGES = {"python", "py", "python3"}
_FENCE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^`]*)$")
_SNIPPET = re.compile(r'^[ \t]*-{1,}8<-{1,}[ \t]+"(?P<path>[^"]+)"[ \t]*$')
_LINE_RANGE = re.compile(r"^(?P<path>.+?)(?::(?P<start>-?\d*))?(?::(?P<end>-?\d*))?$")


@dataclass(frozen=True)
class Block:
    """One Python code block of a page."""

    line: int
    code: str
    skipped: bool


def expand_snippets(text: str, depth: int = 0) -> str:
    """Return ``text`` with every ``--8<-- "FILE"`` line replaced by the file content.

    Paths are relative to the repository root, as in ``mkdocs.yml``. Line ranges
    (``FILE:3`` or ``FILE:3:10``) are honored. A missing file is left as is: the
    documentation build reports it.
    """
    if depth > 5:
        return text
    lines: list[str] = []
    for line in text.splitlines():
        match = _SNIPPET.match(line)
        if match is None:
            lines.append(line)
            continue
        included = _read_snippet(match["path"])
        if included is None:
            lines.append(line)
        else:
            lines.extend(expand_snippets(included, depth + 1).splitlines())
    return "\n".join(lines)


def _read_snippet(spec: str) -> str | None:
    """Return the included lines of a snippet specification, or ``None``."""
    candidate = ROOT / spec
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    match = _LINE_RANGE.match(spec)
    if match is None:
        return None
    path = ROOT / match["path"]
    if not path.is_file():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    start = int(match["start"]) if match["start"] else 1
    end = int(match["end"]) if match["end"] else len(lines)
    return "\n".join(lines[max(start, 1) - 1 : end])


def extract_blocks(text: str) -> list[Block]:
    """Return the Python code blocks of a Markdown text, in order."""
    blocks: list[Block] = []
    lines = text.splitlines()
    index = 0
    previous = ""
    while index < len(lines):
        match = _FENCE.match(lines[index])
        if match is None:
            if lines[index].strip():
                previous = lines[index].strip()
            index += 1
            continue
        fence, indent = match["fence"], match["indent"]
        info = match["info"].strip()
        language = re.split(r"[\s{]", info, maxsplit=1)[0].lstrip(".").lower() if info else ""
        start = index + 1
        end = start
        closing = re.compile(rf"^[ \t]*{re.escape(fence[0])}{{{len(fence)},}}[ \t]*$")
        while end < len(lines) and closing.match(lines[end]) is None:
            end += 1
        if language in PYTHON_LANGUAGES:
            body = [_dedent(line, indent) for line in lines[start:end]]
            blocks.append(Block(start, "\n".join(body), skipped=previous == SKIP_MARKER))
        previous = ""
        index = end + 1
    return blocks


def _dedent(line: str, indent: str) -> str:
    """Remove the indentation of the opening fence from a line of its block."""
    return line[len(indent) :] if line.startswith(indent) else line


def run_page(page: Path) -> list[dict[str, object]]:
    """Run the blocks of one page in this process and return one result per block."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    namespace: dict[str, object] = {"__name__": "__docs__"}
    results: list[dict[str, object]] = []
    text = expand_snippets(page.read_text(encoding="utf-8"))
    for block in extract_blocks(text):
        if block.skipped:
            results.append({"line": block.line, "status": "skipped"})
            continue
        started = time.perf_counter()
        try:
            exec(compile(block.code, f"{page.name}:{block.line}", "exec"), namespace)  # noqa: S102
        except BaseException:  # report everything, including SystemExit
            results.append(
                {
                    "line": block.line,
                    "status": "failed",
                    "seconds": time.perf_counter() - started,
                    "error": traceback.format_exc(),
                }
            )
        else:
            results.append(
                {"line": block.line, "status": "passed", "seconds": time.perf_counter() - started}
            )
        finally:
            plt.close("all")
    return results


def _check_page(page: Path, timeout: float) -> tuple[Path, list[dict[str, object]], float]:
    """Run one page in a child process inside a fresh temporary directory."""
    environment = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fgx-docs-") as workdir:
        try:
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--run-page", str(page)],
                cwd=workdir,
                env=environment,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            error = f"page timed out after {timeout:.0f} s"
            return page, [{"line": 0, "status": "failed", "error": error}], timeout
    elapsed = time.perf_counter() - started
    marker = completed.stdout.rfind("\n__RESULTS__")
    if completed.returncode != 0 or marker < 0:
        error = f"the page process exited with code {completed.returncode}\n{completed.stderr}"
        return page, [{"line": 0, "status": "failed", "error": error}], elapsed
    results = json.loads(completed.stdout[marker + len("\n__RESULTS__") :])
    return page, results, elapsed


def _pages(arguments: list[str]) -> list[Path]:
    """Return the pages to check: the given ones, or every page under ``docs/``."""
    if arguments:
        return [Path(argument).resolve() for argument in arguments]
    return sorted(path for path in DOCS.rglob("*.md") if "scripts" not in path.parts)


def main() -> int:
    """Check the pages and print a report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("pages", nargs="*", help="pages to check (default: every page)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="pages run at once")
    parser.add_argument("--timeout", type=float, default=900.0, help="seconds allowed per page")
    parser.add_argument("--run-page", help=argparse.SUPPRESS)
    arguments = parser.parse_args()

    if arguments.run_page:
        results = run_page(Path(arguments.run_page))
        print("\n__RESULTS__" + json.dumps(results))
        return 0

    pages = _pages(arguments.pages)
    with ThreadPoolExecutor(max_workers=max(arguments.jobs, 1)) as pool:
        outcomes = list(pool.map(lambda page: _check_page(page, arguments.timeout), pages))

    counts = {"passed": 0, "failed": 0, "skipped": 0}
    for page, results, elapsed in outcomes:
        relative = page.relative_to(ROOT) if page.is_relative_to(ROOT) else page
        if not results:
            continue
        summary = ", ".join(
            f"{sum(result['status'] == status for result in results)} {status}"
            for status in counts
            if any(result["status"] == status for result in results)
        )
        print(f"{relative}: {summary} ({elapsed:.1f} s)")
        for result in results:
            counts[str(result["status"])] += 1
            if result["status"] == "failed":
                print(f"  FAILED block at line {result['line']}:")
                for line in str(result["error"]).rstrip().splitlines():
                    print(f"    {line}")
    print(
        f"\n{counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped "
        f"in {len(pages)} pages"
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
