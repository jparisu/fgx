"""Points layer: the model prediction of every row of the reference dataset."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fgx.coring import ExplanationContext
from fgx.explaining._shared import class_names
from fgx.explaining.layering._shared import ordered_classes, raw_data
from fgx.explaining.layering.Layer import Layer
from fgx.visualizing import Color, Scatter, ScatterParameter
from fgx.visualizing.elementing.paneling import Panel


class PointsLayer(Layer):
    """Draw every row of the reference dataset at ``(feature value, model prediction)``.

    For a classifier the height is the probability of the selected class and
    each point takes the color of its predicted class. A categorical feature's
    points sit at their category position ``0 .. gamma - 1``.
    """

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        """Store the params that override the defaults.

        Args:
            params: Overrides of :meth:`default_params`.

        Raises:
            TypeError: If ``params`` is not a mapping.
            ValueError: If ``params`` holds an unknown name.
        """
        super().__init__(None, params)

    def draws_one_class(self) -> bool:
        """Return ``True``: for a classifier the height is one class probability.

        Returns:
            ``True``.
        """
        return True

    def default_params(self) -> dict[str, Any]:
        """Return the default style of the points.

        Returns:
            ``color`` (without classes), ``size`` (area in points^2),
            ``alpha`` and the class ``palette``.
        """
        return {"color": "grey", "size": 15.0, "alpha": 0.5, "palette": "tab10"}

    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw the points, colored by predicted class for a classifier.

        Args:
            context: An explanation context studying one feature.
            panel: The panel to draw on.
            class_selector: Class whose probability is the height (the first
                class by default).

        Raises:
            ValueError: If ``class_selector`` names no class of the model.
        """
        style = self.style()
        raw = raw_data(context, class_selector)
        params = ScatterParameter(size=style["size"], alpha=style["alpha"])
        if raw.classes is not None:
            labels = raw.classes.tolist()
            classes = ordered_classes(labels, class_names(context))
            lookup = {
                name: Color.from_palette(style["palette"], index, max(len(classes), 2))
                for index, name in enumerate(classes)
            }
            params.colors = [lookup[label] for label in labels]
        else:
            params.color = Color.from_name(style["color"])
        panel.draw(Scatter(list(raw.x), list(raw.y), params))
