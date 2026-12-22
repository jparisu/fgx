"""Data of the interactive figures of ``fgx.mathing.dataholding``, computed with fgx."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from fgx.mathing.dataholding import Grid, HyperPlane

# The functions and statistics the HyperPlane figure offers.
FUNCTIONS: dict[str, tuple[str, Callable[..., Any]]] = {
    "product": ("temp * (1 - hum)", lambda temp, hum: temp * (1 - hum)),
    "sum": ("temp + 10 * hum", lambda temp, hum: temp + 10 * hum),
    "wave": ("np.sin(temp / 6) + hum", lambda temp, hum: np.sin(temp / 6) + hum),
    "bowl": ("(temp - 20) ** 2 * hum", lambda temp, hum: (temp - 20) ** 2 * hum),
}
STATISTICS = ["sum", "mean", "median", "max", "min"]


def grid_points() -> dict[str, Any]:
    """Grids of 1 to 8 ``temp`` values and 1 to 5 ``hum`` values, as Grid describes them."""
    cases = {}
    for n_temp in range(1, 9):
        for n_hum in range(1, 6):
            grid = Grid({"temp": np.arange(n_temp) * 10.0, "hum": np.arange(n_hum) * 0.25})
            cases[f"{n_temp}x{n_hum}"] = {
                "temp": grid["temp"].tolist(),
                "hum": grid["hum"].tolist(),
                "code": (
                    f'grid = Grid({{"temp": np.arange({n_temp}) * 10.0, '
                    f'"hum": np.arange({n_hum}) * 0.25}})'
                ),
                "calls": [
                    ["grid.dim()", repr(grid.dim())],
                    ["grid.shape()", repr(grid.shape())],
                    ["grid.keys()", repr(grid.keys())],
                    ['grid["temp"].tolist()', repr(grid["temp"].tolist())],
                ],
                "points": [
                    [repr(tuple(float(v) for v in grid.point(i, j))) for j in range(n_hum)]
                    for i in range(n_temp)
                ],
            }
    return {"sizes": {"temp": 8, "hum": 5}, "start": {"temp": 4, "hum": 3}, "cases": cases}


def hyperplane_reduce() -> dict[str, Any]:
    """A HyperPlane of each function over one grid, and every reduce of it."""
    grid = Grid({"temp": np.arange(9) * 5.0, "hum": np.arange(5) * 0.25})
    n_temp, n_hum = grid.shape()
    functions = {}
    for key, (text, function) in FUNCTIONS.items():
        plane = HyperPlane.from_function(grid, function)
        reduced = {}
        for axis in ("hum", "temp"):
            for statistic in STATISTICS:
                line = plane.reduce(axis, statistic)
                reduced[f"{axis}:{statistic}"] = {
                    "values": [float(line[k]) for k in range(line.shape()[0])],
                    "keys": repr(line.grid().keys()),
                    "shape": repr(line.shape()),
                }
        functions[key] = {
            "text": text,
            "values": [[float(plane[i, j]) for j in range(n_hum)] for i in range(n_temp)],
            "reduced": reduced,
        }
    return {
        "code": 'grid = Grid({"temp": np.arange(9) * 5.0, "hum": np.arange(5) * 0.25})',
        "temp": grid["temp"].tolist(),
        "hum": grid["hum"].tolist(),
        "shape": repr(grid.shape()),
        "statistics": STATISTICS,
        "functions": functions,
    }


def figure() -> dict[str, Any]:
    """The data of the two figures of the package: a grid, and a HyperPlane over one."""
    return {"grid": grid_points(), "hyperplane": hyperplane_reduce()}


FIGURE = figure
# Each class page shows its own figure.
PAGES = {"Grid": ("grid", {}), "HyperPlane": ("hyperplane", {})}
