"""Data of the interactive figure of ``fgx.mathing.randoming``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.mathing.randoming import RandomGenerator

N = 40


def same_seed() -> dict[str, Any]:
    """Draws of two generators: with the same seed, with different seeds, and after a reset."""
    same_a, same_b = RandomGenerator(7), RandomGenerator(7)
    other_a, other_b = RandomGenerator(7), RandomGenerator(8)
    again = RandomGenerator(7)
    first = again.rand(N)
    again.reset()
    pairs = {
        "same": (
            ["a = RandomGenerator(7)", "b = RandomGenerator(7)"],
            ["a.rand(40)", "b.rand(40)"],
            same_a.rand(N),
            same_b.rand(N),
        ),
        "different": (
            ["a = RandomGenerator(7)", "b = RandomGenerator(8)"],
            ["a.rand(40)", "b.rand(40)"],
            other_a.rand(N),
            other_b.rand(N),
        ),
        "reset": (
            ["rng = RandomGenerator(7)", "first = rng.rand(40)", "rng.reset()"],
            ["first", "rng.rand(40)"],
            first,
            again.rand(N),
        ),
    }
    cases = {}
    for key, (setup, (x_label, y_label), x, y) in pairs.items():
        cases[key] = {
            "x": np.round(x, 5).tolist(),
            "y": np.round(y, 5).tolist(),
            "labels": [x_label, y_label],
            "lines": [
                *setup,
                f"{x_label}[:3]  →  {np.round(x[:3], 4)!r}",
                f"{y_label}[:3]  →  {np.round(y[:3], 4)!r}",
            ],
        }
    return {"n": N, "cases": cases}


FIGURE = same_seed
PAGES: dict[str, tuple[str, dict[str, str]]] = {"": ("pairs", {}), "RandomGenerator": ("pairs", {})}
