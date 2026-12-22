"""Package-private helpers of :mod:`fgx.visualizing`.

plotly (and kaleido, its static-image exporter) are optional dependencies
installed with :data:`PLOTLY_INSTALL_HINT` (fgx installs from GitHub). No module
of :mod:`fgx` imports them at import time: plotly code paths call :func:`require_plotly` or
:func:`require_make_subplots` when they run, and static image export calls
:func:`require_kaleido`, so a matplotlib-only installation imports and works.

:func:`as_float_array` and :func:`finite_runs` read coordinates as floats and
split them at non-finite values, so every line and area
element draws a NaN as a gap on both backends.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

import numpy as np

PLOTLY_INSTALL_HINT = 'pip install "fgx[plotly] @ git+https://github.com/jparisu/fgx.git"'
"""Shell command that installs the optional plotly backend (plotly and kaleido)."""


def require_plotly() -> ModuleType:
    """Return the ``plotly.graph_objects`` module.

    Returns:
        The imported ``plotly.graph_objects`` module.

    Raises:
        ImportError: If plotly is not installed; the message carries the
            :data:`PLOTLY_INSTALL_HINT`.
    """
    try:
        return importlib.import_module("plotly.graph_objects")
    except ImportError as error:
        raise ImportError(
            f"The plotly backend needs the optional plotly dependency: {PLOTLY_INSTALL_HINT}"
        ) from error


def require_make_subplots() -> Callable[..., Any]:
    """Return ``plotly.subplots.make_subplots``.

    Returns:
        The ``make_subplots`` factory of plotly.

    Raises:
        ImportError: If plotly is not installed; the message carries the
            :data:`PLOTLY_INSTALL_HINT`.
    """
    try:
        module = importlib.import_module("plotly.subplots")
    except ImportError as error:
        raise ImportError(
            f"The plotly backend needs the optional plotly dependency: {PLOTLY_INSTALL_HINT}"
        ) from error
    factory: Callable[..., Any] = module.make_subplots
    return factory


def require_kaleido() -> None:
    """Check that kaleido, plotly's static image exporter, is installed.

    kaleido is only checked for, never imported: plotly imports it itself when
    it writes a static image.

    Raises:
        ImportError: If kaleido is not installed; the message carries the
            :data:`PLOTLY_INSTALL_HINT`.
    """
    try:
        found = importlib.util.find_spec("kaleido") is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        raise ImportError(
            "Static image export (png/jpg/webp/svg/pdf) of plotly figures needs kaleido: "
            f"{PLOTLY_INSTALL_HINT}. HTML and JSON export work without it."
        )


def finite_runs(*arrays: np.ndarray, min_size: int = 2) -> list[np.ndarray]:
    """Return the index runs of consecutive positions where every array is finite.

    Args:
        *arrays: Equal-length one-dimensional float arrays (at least one).
        min_size: Minimum number of positions a run must have to be returned.

    Returns:
        One ascending index array per run of at least ``min_size`` consecutive
        positions at which all ``arrays`` are finite; a non-finite value in any
        array splits the data (a gap).

    Raises:
        ValueError: If no array is given or the arrays differ in length.
    """
    if not arrays:
        raise ValueError("finite_runs needs at least one array")
    size = arrays[0].size
    if any(array.size != size for array in arrays):
        raise ValueError("finite_runs arrays must have the same length")
    finite = np.ones(size, dtype=bool)
    for array in arrays:
        finite &= np.isfinite(array)
    indices = np.flatnonzero(finite)
    if indices.size == 0:
        return []
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return [run for run in runs if run.size >= max(min_size, 1)]


def as_float_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return ``values`` as a flat float array.

    Args:
        values: Numbers (``None`` is read as NaN).

    Returns:
        A one-dimensional float64 array.
    """
    return np.asarray(
        [np.nan if value is None else value for value in values]
        if isinstance(values, list | tuple)
        else values,
        dtype=float,
    ).reshape(-1)


def finite_max(values: Sequence[float] | np.ndarray) -> float:
    """Return the largest finite value, or ``0.0`` when there is none.

    Args:
        values: Numbers (NaN and infinities are ignored).

    Returns:
        The largest finite value.
    """
    array = np.asarray(values, dtype=float).reshape(-1)
    finite = array[np.isfinite(array)]
    return float(finite.max()) if finite.size else 0.0
