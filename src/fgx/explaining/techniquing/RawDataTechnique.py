"""Raw-data technique: a scatter of the base dataset points."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.explaining.techniquing._shared import RenderRequest, merge_params, render_plotter
from fgx.explaining.techniquing.Technique import Technique
from fgx.visualizing import Color, ScatterParameter, ScatterPlot
from fgx.visualizing.elementing.canvasing import Canvas


class RawDataTechnique(Technique):
    """Raw data: a scatter of ``(feature value, model response)`` base points.

    When per-point class labels are available (classification), points are
    colored by class.
    """

    def locality_name(self) -> str | None:
        """Return ``None``: the technique draws the raw data only.

        Returns:
            ``None``.
        """
        return None

    def draws_one_class(self) -> bool:
        """Return ``True``: for a classifier the y axis is one class probability.

        The points are colored by predicted class, but their height is the
        probability of the selected class, so the grid names that class.

        Returns:
            ``True``.
        """
        return True

    def default_params(self) -> dict[str, Any]:
        """Return the default scatter style.

        Returns:
            The style keys and their default values.
        """
        return {"color": "grey", "size": 15.0, "alpha": 0.5, "palette": "tab10"}

    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Draw the ``(feature value, response)`` scatter, colored by class if any.

        A categorical feature's points sit at their category position
        ``0 .. gamma - 1``.

        Args:
            request: The cell's raw data.
            canvas: Target cell canvas.
            backend: ``"matplotlib"`` or ``"plotly"``.
            params: Optional overrides of :meth:`default_params`.

        Raises:
            ValueError: If the request has no raw data, or the backend is not
                supported.
        """
        if request.raw_x is None or request.raw_y is None:
            raise ValueError("RawDataTechnique requires raw_x and raw_y")
        style = merge_params(self.default_params(), params)
        scatter_params = ScatterParameter(size=style["size"], alpha=style["alpha"])
        if request.raw_classes is not None:
            scatter_params.colors = self._class_colors(
                request.raw_classes, request.classes, style["palette"]
            )
        else:
            scatter_params.color = Color.from_name(style["color"])
        plotter = ScatterPlot(list(request.raw_x), list(request.raw_y), scatter_params)
        render_plotter(plotter, canvas, backend)

    @staticmethod
    def _class_colors(labels: np.ndarray, classes: list[Any] | None, palette: str) -> list[Color]:
        # Use the model's class order (shared with the stacked techniques) so a
        # class keeps the same color across every row; fall back to appearance.
        ordered = classes if classes else list(dict.fromkeys(labels.tolist()))
        lookup = {
            category: Color.from_palette(palette, index, max(len(ordered), 2))
            for index, category in enumerate(ordered)
        }
        return [lookup[label] for label in labels.tolist()]
