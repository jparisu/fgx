"""Abstract backend figure/grid builder."""

from __future__ import annotations

from abc import ABC, abstractmethod

from fgx.visualizing.composing.GridShape import GridShape
from fgx.visualizing.composing.PanelGrid import PanelGrid


class FigureBuilder(ABC):
    """Build a :class:`PanelGrid` of cell canvases from a :class:`GridShape`."""

    @abstractmethod
    def build(self, shape: GridShape) -> PanelGrid:
        """Create the backend figure and return its cell grid."""
