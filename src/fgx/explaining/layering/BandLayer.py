"""Band layer: the spread of the predictions around the mean of a locality."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fgx.coring import ExplanationContext
from fgx.explaining._shared import BAND_MODES, validate_choice
from fgx.explaining.layering._shared import (
    as_list,
    explanation_summary,
    feature_positions,
    palette,
)
from fgx.explaining.layering.Layer import Layer
from fgx.visualizing import Area, AreaParameter, Color
from fgx.visualizing.elementing.paneling import Panel


class BandLayer(Layer):
    """Draw the spread of the predictions around the locality-weighted mean.

    Two shaded bands: one and two weighted standard deviations around the mean
    (``mode="std"``), or the weighted minimum and maximum (``mode="minmax"``,
    drawn twice). Where no instance supports a feature value the band has a
    gap. The color follows the locality (light blue for ``uniform``,
    burlywood for ``marginal``, green for ``kernel``).
    """

    def __init__(self, locality: str = "uniform", params: Mapping[str, Any] | None = None) -> None:
        """Store the locality and the params that override the defaults.

        Args:
            locality: Name of the context locality whose spread is drawn.
            params: Overrides of :meth:`default_params`.

        Raises:
            TypeError: If ``locality`` is not a string or ``params`` is not a
                mapping.
            ValueError: If ``params`` holds an unknown name.
        """
        super().__init__(locality, params)

    def draws_one_class(self) -> bool:
        """Return ``True``: a classifier is drawn through one class probability.

        Returns:
            ``True``.
        """
        return True

    def default_params(self) -> dict[str, Any]:
        """Return the default style of the band.

        Returns:
            ``color``, ``mode`` (``"std"`` or ``"minmax"``) and ``alpha`` (the
            opacity of the inner band; the outer one has half of it).
        """
        return {"color": palette(self._locality)[0], "mode": "std", "alpha": 0.25}

    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw the outer (two std) band, then the inner (one std) band.

        Args:
            context: An explanation context studying one feature.
            panel: The panel to draw on.
            class_selector: Class of a classifier (by default the second of
                two classes, the first otherwise).

        Raises:
            KeyError: If the context has no locality of the layer's name.
            ValueError: If ``mode`` is not ``"std"`` or ``"minmax"``.
        """
        style = self.style()
        mode = validate_choice("mode", style["mode"], BAND_MODES)
        summary = explanation_summary(context, str(self._locality), class_selector)
        x = as_list(feature_positions(summary))
        color = Color.from_name(style["color"])
        for level, alpha in ((2.0, style["alpha"] * 0.5), (1.0, style["alpha"])):
            band = summary.band(mode=mode, k=level)
            panel.draw(
                Area(
                    x,
                    as_list(band.upper),
                    as_list(band.lower),
                    AreaParameter(color=color, alpha=alpha),
                )
            )
