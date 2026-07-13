"""Abstract explanation-plot technique."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from fgx.explaining.techniquing._shared import RenderRequest
from fgx.visualizing.elementing.canvasing import Canvas


class Technique(ABC):
    """A recipe that turns an explanation summary into a rendered cell.

    A technique declares which named locality it needs (so the facade can
    generate the right explanation), its default visual style, and how to draw
    into a cell canvas using ``visualizing.plotting`` derived plotters.
    """

    @abstractmethod
    def locality_name(self) -> str | None:
        """Return the named locality to generate, or ``None`` for raw data."""

    @abstractmethod
    def default_params(self) -> dict[str, Any]:
        """Return the default render style for this technique."""

    @abstractmethod
    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Draw the technique into ``canvas`` for the given ``backend``."""
