"""fgx imports and renders with matplotlib only when plotly is not installed.

Each check runs in a fresh interpreter where ``sys.modules['plotly']`` (and
``kaleido``) is ``None`` before fgx is imported, which makes every
``import plotly...`` fail exactly as on a matplotlib-only installation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import fgx

_SRC = str(Path(fgx.__file__).resolve().parents[1])

_PRELUDE = """
import sys
sys.modules["plotly"] = None
sys.modules["kaleido"] = None
import matplotlib
matplotlib.use("Agg")
"""

_SUBPACKAGES = (
    "fgx.coring",
    "fgx.mathing",
    "fgx.visualizing",
    "fgx.explaining",
    "fgx.datasetting",
    "fgx._validating",
    "fgx.utilizing",
)


def _run(body: str) -> dict[str, object]:
    """Run ``body`` after the plotly-hiding prelude and return its JSON output."""
    env = {**os.environ, "MPLBACKEND": "Agg"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [_SRC, env.get("PYTHONPATH")]))
    script = _PRELUDE + textwrap.dedent(body)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result: dict[str, object] = json.loads(completed.stdout.strip().splitlines()[-1])
    return result


def test_every_subpackage_imports_without_plotly() -> None:
    result = _run(
        f"""
        import importlib, json
        import fgx
        failures = {{}}
        for name in {_SUBPACKAGES!r}:
            try:
                importlib.import_module(name)
            except Exception as error:
                failures[name] = f"{{type(error).__name__}}: {{error}}"
        loaded = sorted(
            name for name, module in sys.modules.items()
            if module is not None and name.split(".")[0] in ("plotly", "kaleido")
        )
        print(json.dumps({{"failures": failures, "loaded": loaded}}))
        """
    )
    assert result["failures"] == {}
    assert result["loaded"] == []


def test_matplotlib_render_and_png_export_without_plotly() -> None:
    result = _run(
        """
        import json
        from fgx.visualizing import (
            GridShape, LineCloud, Line, MatplotlibFigureBuilder, StackedArea,
        )
        panel = MatplotlibFigureBuilder().build(GridShape(rows=2, cols=1, distribution_row=True))
        Line([0, 1, 2], [0, float("nan"), 1]).render_matplotlib(panel.cell(0, 0))
        LineCloud([[0, 1, 2], [1, 0, 1]], widths=[[1, 2, 1], [2, 1, 2]]).render_matplotlib(
            panel.cell(1, 0)
        )
        StackedArea([0, 1], [[0.5, 0.5], [0.5, 0.5]]).render_matplotlib(
            panel.distribution_cell(0)
        )
        png = panel.figure_panel().to_bytes("png")
        print(json.dumps({"png": png[:8].hex(), "size": len(png)}))
        """
    )
    assert result["png"] == b"\x89PNG\r\n\x1a\n".hex()
    assert int(result["size"]) > 1000  # type: ignore[call-overload]


@pytest.mark.parametrize(
    "call",
    [
        "PlotlyFigureBuilder().build(GridShape(rows=1, cols=1))",
        "SurfaceFigureBuilder().build('plotly')",
        "Line([0, 1], [0, 1]).render_plotly(PlotlyPanel(None))",
    ],
)
def test_choosing_plotly_raises_with_install_hint(call: str) -> None:
    result = _run(
        f"""
        import json
        from fgx.visualizing import GridShape, Line, PlotlyPanel, PlotlyFigureBuilder
        from fgx.visualizing._surfacing import SurfaceFigureBuilder
        try:
            {call}
        except ImportError as error:
            print(json.dumps({{"error": str(error)}}))
        else:
            print(json.dumps({{"error": None}}))
        """
    )
    assert result["error"] is not None
    assert "fgx[plotly]" in str(result["error"])
