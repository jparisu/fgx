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

    def draws_one_class(self) -> bool:
        """Return whether the technique draws one class of a classifier.

        Such a technique draws the probability of the selected class (the
        grid's ``class_selector``, the first class by default), and the grid
        names that class in the row label. Techniques that draw every class
        (stacked areas, class densities, the data colored by class) do not.

        Returns:
            ``False``; techniques that draw one class override it.
        """
        return False

    @abstractmethod
    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Draw the technique into ``canvas`` for the given ``backend``."""
