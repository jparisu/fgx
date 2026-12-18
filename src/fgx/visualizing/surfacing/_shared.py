"""Package-private helpers shared by the 3D curtain areas (ridge and wall areas)."""

from __future__ import annotations

import numpy as np

from fgx.visualizing._shared import finite_runs


def curtain_polygons(u: np.ndarray, z: np.ndarray, baseline: float) -> list[np.ndarray]:
    """Return the in-plane outlines of a vertical curtain between a curve and a baseline.

    The curtain stands in a plane spanned by an in-plane axis ``u`` and the
    vertical ``z`` axis. Each run of consecutive finite ``(u, z)`` points becomes
    one closed outline (the curve, then down to the baseline and back), so a
    non-finite value splits the curtain (a gap). A single isolated point gives a
    degenerate (invisible) outline.

    Args:
        u: In-plane coordinates of the curve.
        z: Curve heights (same length as ``u``).
        baseline: Constant lower boundary on the z axis.

    Returns:
        One ``(n, 2)`` array of ``(u, z)`` outline vertices per run.
    """
    polygons: list[np.ndarray] = []
    for run in finite_runs(u, z, min_size=1):
        top = np.column_stack((u[run], z[run]))
        bottom = np.array([[u[run[-1]], baseline], [u[run[0]], baseline]])
        polygons.append(np.concatenate((top, bottom)))
    return polygons


def curtain_mesh(
    u: np.ndarray, z: np.ndarray, baseline: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a triangle mesh of a vertical curtain between a curve and a baseline.

    Every finite curve point contributes a baseline vertex and a top vertex;
    two triangles fill each quad between consecutive finite points of the same
    run, so a non-finite value leaves a gap.

    Args:
        u: In-plane coordinates of the curve.
        z: Curve heights (same length as ``u``).
        baseline: Constant lower boundary on the z axis.

    Returns:
        ``(us, zs, i, j, k)``: vertex coordinates (baseline and top vertex
        interleaved) and the three vertex-index arrays of the triangles.
    """
    us: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    i: list[np.ndarray] = []
    j: list[np.ndarray] = []
    k: list[np.ndarray] = []
    offset = 0
    for run in finite_runs(u, z, min_size=1):
        size = run.size
        us.append(np.repeat(u[run], 2))
        zs.append(np.column_stack((np.full(size, baseline), z[run])).reshape(-1))
        bottom_0 = offset + 2 * np.arange(size - 1)
        top_0, bottom_1, top_1 = bottom_0 + 1, bottom_0 + 2, bottom_0 + 3
        i.append(np.column_stack((bottom_0, bottom_0)).reshape(-1))
        j.append(np.column_stack((bottom_1, top_1)).reshape(-1))
        k.append(np.column_stack((top_1, top_0)).reshape(-1))
        offset += 2 * size
    if not us:
        empty_float, empty_int = np.empty(0), np.empty(0, dtype=int)
        return empty_float, empty_float, empty_int, empty_int, empty_int
    return (
        np.concatenate(us),
        np.concatenate(zs),
        np.concatenate(i),
        np.concatenate(j),
        np.concatenate(k),
    )
