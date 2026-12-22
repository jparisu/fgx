"""Run every example of fgx and compute the data of every interactive figure.

The examples mirror ``src/`` under ``examples/fgx/``:

- ``<Class>__example.py`` is an example of that class (or module of functions), and
  ``<package>__example.py`` an example of the package of its folder. Each one runs in a
  fresh process; its code and what it prints are kept. The suffix keeps every file name
  of the repository unique.
- ``<package>__figures.py`` holds ``FIGURE``, a function that returns the data of the
  package's interactive figures, computed with fgx, and ``PAGES``, which says how each
  page shows them: a dict from a part (``""`` for the package page, else a class name) to
  ``(view, choices)``. The package page usually compares its classes; a class page shows
  one class, chosen in ``choices``. The views are drawn by
  ``devs/documentation/js/figures.js``.

Everything is written to one JavaScript data file for the developer pages
(``FGX.examples``); the PNG images an example saves in its working folder go to an
``examples/`` folder next to it, and the page shows them below the output. An example
that fails, or a figure that cannot be computed, makes
the script fail: the check is that they run, never what they print. Run it from the
repository root::

    python examples/build.py                    # writes devs/documentation/data/examples.js
    python examples/build.py --only coring      # only the files whose path holds "coring"
    python examples/build.py --out other.js
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

EXAMPLES = Path(__file__).resolve().parent
ROOT = EXAMPLES.parent
PACKAGE = EXAMPLES / "fgx"
OUTPUT = ROOT / "devs" / "documentation" / "data" / "examples.js"
TIMEOUT = 300  # seconds per example
# One thread per process: the examples and the figures already run side by side.
ONE_THREAD = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1")

# examples/fgx is not the fgx package: never import from it.
if sys.path and Path(sys.path[0]).resolve() == EXAMPLES:
    sys.path.pop(0)


EXAMPLE = "__example"
FIGURES = "__figures"


def page_of(path: Path) -> str:
    """Return the developer page an example or figure belongs to, e.g. ``src/mathing``.

    ``Grid__example.py`` belongs to the page of ``Grid``; ``dataholding__example.py`` and
    ``dataholding__figures.py``, named like their folder, to the page of the package.
    """
    folder = path.parent.relative_to(PACKAGE)
    page = "src" if folder.as_posix() == "." else f"src/{folder.as_posix()}"
    name = path.stem.removesuffix(EXAMPLE).removesuffix(FIGURES)
    if name == path.parent.name:
        return page
    return f"{page}/{name}"


def split_docstring(source: str) -> tuple[str, str]:
    """Return the first-line docstring of a script and the code after it."""
    lines = source.splitlines()
    if lines and lines[0].startswith('"""') and lines[0].endswith('"""') and len(lines[0]) > 6:
        return lines[0].strip('"').strip(), "\n".join(lines[1:]).strip() + "\n"
    return "", source


def run_example(path: Path, images: Path) -> dict[str, Any]:
    """Run one example in a fresh process and return its caption, code, output and images.

    The example runs in an empty folder; every PNG it saves there is copied to ``images``
    (named after the example) and listed, so the page can show it below the output.
    """
    environment = {**os.environ, "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0", **ONE_THREAD}
    saved: list[str] = []
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run(  # noqa: S603 - runs a script of this repository
            [sys.executable, str(path)],
            cwd=folder,
            env=environment,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(done.stderr.strip() or f"exit code {done.returncode}")
        # In the order the example saved them.
        for image in sorted(
            Path(folder).glob("*.png"), key=lambda f: (f.stat().st_mtime_ns, f.name)
        ):
            images.mkdir(parents=True, exist_ok=True)
            target = images / f"{path.stem}--{image.name}"
            shutil.copyfile(image, target)
            saved.append(f"{images.name}/{target.name}")
    caption, code = split_docstring(path.read_text(encoding="utf-8"))
    return {
        "file": path.relative_to(ROOT).as_posix(),
        "caption": caption,
        "code": code,
        "output": done.stdout,
        "images": saved,
    }


def figure_module(path: Path) -> Any:
    """Import a ``<package>__figures.py`` (loaded from its path, not as a package module)."""
    name = "fgx_examples_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_figure(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return the data of a ``<package>__figures.py`` and the pages that show it."""
    module = figure_module(path)
    figure: Callable[[], dict[str, Any]] = module.FIGURE
    views: dict[str, tuple[str, dict[str, Any]]] = module.PAGES
    package = page_of(path)
    pages = {
        package + (f"/{part}" if part else ""): {"figure": package, "view": view, "state": choices}
        for part, (view, choices) in views.items()
    }
    return json.loads(json.dumps(figure(), allow_nan=False)), pages


def build(images: Path, data: dict[str, Any], only: str = "") -> list[str]:
    """Run the examples and figures, put them in ``data`` and return the failures.

    The examples run side by side, each in its own process. The images they save go to
    ``images``, a folder next to the data file. ``only`` keeps the files whose path holds it.
    """
    failures: list[str] = []
    paths = [path for path in sorted(PACKAGE.rglob("*.py")) if only in path.as_posix()]
    for path in paths:
        if not path.stem.endswith((EXAMPLE, FIGURES)):
            name = path.relative_to(ROOT).as_posix()
            failures.append(f"{name}: name it <part>{EXAMPLE}.py or <package>{FIGURES}.py")

    examples = [path for path in paths if path.stem.endswith(EXAMPLE)]
    figures = [path for path in paths if path.stem.endswith(FIGURES)]
    cores = os.cpu_count() or 2
    os.environ.update(ONE_THREAD)  # for the processes that compute the figures
    with (
        ProcessPoolExecutor(max_workers=max(1, cores // 4)) as processes,
        ThreadPoolExecutor(max_workers=max(1, cores // 2)) as threads,
    ):
        computed = [(path, processes.submit(compute_figure, path)) for path in figures]
        runs = [(path, threads.submit(run_example, path, images)) for path in examples]
        for path, run in runs:
            try:
                data["examples"][page_of(path)] = run.result()
                print(f"example  {page_of(path)}")
            except Exception as error:  # report every failure, keep going
                failures.append(f"{path.relative_to(ROOT).as_posix()}: {error}")
        for path, figure in computed:
            try:
                data["figures"][page_of(path)], pages = figure.result()
                data["pages"].update(pages)
                print(f"figure   {page_of(path)}, on {len(pages)} pages")
            except Exception as error:  # report every failure, keep going
                name = path.relative_to(ROOT).as_posix()
                failures.append(f"{name}: {type(error).__name__}: {error}")
    return failures


def empty_data() -> dict[str, Any]:
    """The page data before any example runs."""
    return {
        "generated": date.today().strftime("%d/%m/%Y"),
        "examples": {},
        "figures": {},
        "pages": {},
    }


def previous_data(path: Path) -> dict[str, Any]:
    """The page data of the last build, to update a part of it."""
    if not path.exists():
        return empty_data()
    text = path.read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(text[text.index("{") : text.rindex("}") + 1])
    return data


def main() -> int:
    """Build the data file; return 1 when an example or a figure fails."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, default=OUTPUT, help="data file to write")
    parser.add_argument(
        "--only", default="", help="run only the files whose path holds this text; keep the rest"
    )
    arguments = parser.parse_args()
    images = arguments.out.parent / "examples"
    if arguments.only:
        data = previous_data(arguments.out)
    else:
        data = empty_data()
        shutil.rmtree(images, ignore_errors=True)  # only the images of this run
    failures = build(images, data, arguments.only)
    for failure in failures:
        print(f"FAILED {failure}", file=sys.stderr)
    if failures:
        return 1
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(
        '"use strict";\n\n/* Generated by examples/build.py. Do not edit. */\n'
        f"FGX.examples = {json.dumps(data, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    print(f"{arguments.out}: {len(data['examples'])} examples, {len(data['figures'])} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
