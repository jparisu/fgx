"""Data of the interactive figure of ``fgx.mathing.localiting.kerneling``, computed with fgx."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CyclicKernel,
    DegeneratedKernel,
    EpanechnikovKernel,
    GaussianKernel,
    TriangularKernel,
    UniformKernel,
)

KERNELS: dict[str, type[DegeneratedKernel]] = {
    "GaussianKernel": GaussianKernel,
    "EpanechnikovKernel": EpanechnikovKernel,
    "TriangularKernel": TriangularKernel,
    "UniformKernel": UniformKernel,
}
WIDTHS = [0.5, 1.0, 2.0]
X = np.linspace(-4.0, 4.0, 321)
MONTHS = np.arange(1.0, 13.0)
MONTH_WIDTH = 2.0


def shapes() -> dict[str, Any]:
    """Each kernel around 0 for three widths, and a cyclic kernel over the months."""
    kernels = {}
    for name, kernel_class in KERNELS.items():
        curves = {}
        for width in WIDTHS:
            kernel = kernel_class(Bandwidth.from_widths(np.array([width])))
            curves[repr(width)] = np.round(
                kernel.localities(np.array([0.0]), X.reshape(-1, 1)), 5
            ).tolist()
        kernels[name] = curves
    linear = GaussianKernel(Bandwidth.from_widths(np.array([MONTH_WIDTH])))
    cyclic = CyclicKernel(linear, [12.0])
    months = {}
    for month in MONTHS:
        point = np.array([month])
        months[repr(int(month))] = {
            "linear": np.round(linear.localities(point, MONTHS.reshape(-1, 1)), 5).tolist(),
            "cyclic": np.round(cyclic.localities(point, MONTHS.reshape(-1, 1)), 5).tolist(),
        }
    return {
        "x": X.round(4).tolist(),
        "widths": [repr(w) for w in WIDTHS],
        "kernels": kernels,
        "months": months,
        "month_width": repr(MONTH_WIDTH),
    }


FIGURE = shapes
# The package page compares the kernels at one width; a kernel page shows its own at three.
PAGES = {
    "": ("compare", {}),
    **{name: ("one", {"kernel": name}) for name in KERNELS},
    "Bandwidth": ("one", {"kernel": "GaussianKernel"}),
    "CyclicKernel": ("cyclic", {}),
}
