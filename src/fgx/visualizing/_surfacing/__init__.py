"""Backend-agnostic 3D drawing: ridge areas, 3D lines/points, and ridgelines."""

from fgx.visualizing._surfacing.Line3D import Line3D
from fgx.visualizing._surfacing.RidgeArea import RidgeArea
from fgx.visualizing._surfacing.RidgelinePlot import RidgelinePlot
from fgx.visualizing._surfacing.Scatter3D import Scatter3D
from fgx.visualizing._surfacing.SurfaceFigureBuilder import SurfaceFigureBuilder
from fgx.visualizing._surfacing.WallArea import WallArea

__all__ = [
    "Line3D",
    "RidgeArea",
    "RidgelinePlot",
    "Scatter3D",
    "SurfaceFigureBuilder",
    "WallArea",
]
