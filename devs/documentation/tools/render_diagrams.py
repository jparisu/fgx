"""Render the PlantUML diagrams of the developer pages to SVG, next to their sources.

Needs Java, Graphviz and the PlantUML jar; ``make diagrams`` downloads the jar once.
Run from the repository root:

    PLANTUML_JAR=.cache/plantuml/plantuml.jar python devs/documentation/tools/render_diagrams.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

DIAGRAMS = Path("devs/documentation/diagrams")


def main() -> int:
    """Render every ``.puml`` file of the diagrams folder; return the exit code."""
    jar = Path(os.environ.get("PLANTUML_JAR", ".cache/plantuml/plantuml.jar"))
    if not jar.is_file():
        print(f"PlantUML jar not found at {jar}; run `make diagrams`.", file=sys.stderr)
        return 1
    sources = sorted(str(path) for path in DIAGRAMS.rglob("*.puml"))
    command = ["java", "-Djava.awt.headless=true", "-jar", str(jar), "-tsvg", "-charset", "UTF-8"]
    subprocess.run([*command, "-failfast2", *sources], check=True)
    print(f"{len(sources)} diagrams rendered to SVG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
