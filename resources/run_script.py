#!/usr/bin/env python3
"""Helper to run any project script with the local src/ on the Python path.

Usage:
    python resources/run_script.py <script_path> [script_args...]

Examples:
    python resources/run_script.py apps/run_validation.py --help
    python resources/run_script.py apps/run_validation.py --reports-dir /tmp/reports
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

# Ensure local src/ is importable
_src = Path(__file__).parent.parent / "src"
if _src.exists() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(1)

script_path = Path(sys.argv[1]).resolve()
sys.argv = [str(script_path)] + sys.argv[2:]
runpy.run_path(str(script_path), run_name="__main__")
