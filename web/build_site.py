"""Assemble the GitHub Pages site: the landing page, the web app and the developer pages.

Run from the repository root, after building the web app's wheel and the developer
pages' data (and, for the diagrams, their SVG files):

    python web/build_site.py --out _site

The site gets ``index.html`` (this folder), ``experiments/`` (``apps/experiments``) and
``devs/`` (``devs/documentation``). Each part also works alone.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PARTS = {Path("apps/experiments"): "experiments", Path("devs/documentation"): "devs"}
"""Source folder of each part, and its path in the site."""

SKIP = shutil.ignore_patterns("tests", "tools", "package.json", "__pycache__", "*.puml")
"""Files the site does not serve: tests, build tools and diagram sources."""


def build(out: Path) -> None:
    """Write the site into ``out``, replacing what is there."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(Path("web/index.html"), out / "index.html")
    for source, target in PARTS.items():
        shutil.copytree(source, out / target, ignore=SKIP)


def main() -> None:
    """Parse the arguments and build the site."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, default=Path("_site"), help="output folder")
    out = parser.parse_args().out
    build(out)
    print(f"Site written to {out}/")


if __name__ == "__main__":
    main()
