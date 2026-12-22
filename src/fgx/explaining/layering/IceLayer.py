"""ICE layer: the per-instance prediction curves of a locality."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.explaining._shared import validate_choice
from fgx.explaining.layering._shared import (
    as_list,
    explanation_summary,
    feature_positions,
    marginal_spans,
    palette,
    selected_rows,
)
from fgx.explaining.layering.Layer import Layer
from fgx.visualizing import Color, LineCloud
from fgx.visualizing.elementing.paneling import Panel

ICE_MODES = ("opacity", "width")
"""How the ICE curves show their locality weight: by opacity or by line width."""


class IceLayer(Layer):
    """Draw the ICE curves of a locality: one prediction curve per instance.

    Each curve is clipped where its normalized locality weight is below
    ``threshold``, and the kept part is split into its contiguous runs, so a
    uniform locality draws full ICE curves (PDP), a marginal one per-bin
    segments (m-ICE) and a kernel one local curves (l-ICE). An m-ICE curve in a
    bin holding one grid value is drawn flat across the bin.

    In ``"opacity"`` mode every curve has one opacity, which adapts to how many
    curves overlap unless ``alpha`` sets it. In ``"width"`` mode each point's
    line width grows with its weight, from ``min_width`` (weight 0) to
    ``max_width`` (weight 1). The ``kernel`` locality uses ``"width"`` by
    default; the colors follow the locality (blue for ``uniform``, brown for
    ``marginal``, green for ``kernel``).
    """

    def __init__(self, locality: str = "uniform", params: Mapping[str, Any] | None = None) -> None:
        """Store the locality and the params that override the defaults.

        Args:
            locality: Name of the context locality whose ICE curves are drawn.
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
        """Return the default style of the ICE curves.

        Returns:
            ``color``, ``mode`` (``"opacity"`` or ``"width"``), ``alpha``
            (``None``: adaptive opacity), ``min_alpha`` / ``max_alpha`` /
            ``alpha_factor`` of the adaptive opacity, ``linewidth``,
            ``min_width`` / ``max_width`` of the width mode, ``threshold`` (the
            weight below which a curve is clipped) and ``max_lines`` (``None``:
            every curve).
        """
        kernel = self._locality == "kernel"
        return {
            "color": palette(self._locality)[0],
            "mode": "width" if kernel else "opacity",
            # None -> the opacity adapts to the effective line overlap (fewer
            # overlapping lines render more opaque, floored at min_alpha); a
            # float applies that opacity to every line.
            "alpha": 0.25 if kernel else None,
            "min_alpha": 0.15,
            "max_alpha": 1.0,
            "alpha_factor": 12.0,
            "linewidth": 0.8,
            "min_width": 0.2,
            "max_width": 2.7,
            "threshold": 0.05,
            "max_lines": None,
        }

    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw the ICE curves as one bundled cloud.

        Args:
            context: An explanation context studying one feature.
            panel: The panel to draw on.
            class_selector: Class of a classifier (by default the second of
                two classes, the first otherwise).

        Raises:
            KeyError: If the context has no locality of the layer's name.
            ValueError: If ``mode`` is not ``"opacity"`` or ``"width"``.
        """
        style = self.style()
        mode = validate_choice("mode", style["mode"], ICE_MODES)
        summary = explanation_summary(context, str(self._locality), class_selector)
        x = feature_positions(summary)
        ice = summary.ice_curves()
        rows = selected_rows(ice.curves.shape[0], style["max_lines"])
        weights = np.asarray(ice.weights, dtype=float)[rows]
        color = Color.from_name(style["color"])
        mask = weights >= style["threshold"]
        spans = marginal_spans(context, str(self._locality), x)
        if mode == "width":
            alpha = style["alpha"] if style["alpha"] is not None else style["min_alpha"]
            span = style["max_width"] - style["min_width"]
            cloud = LineCloud(
                ice.curves[rows],
                x=as_list(x),
                mask=mask,
                color=color,
                alpha=alpha,
                widths=style["min_width"] + weights * span,
                point_spans=spans,
            )
        else:
            cloud = LineCloud(
                ice.curves[rows],
                x=as_list(x),
                mask=mask,
                color=color,
                alpha=style["alpha"],
                min_alpha=style["min_alpha"],
                max_alpha=style["max_alpha"],
                alpha_factor=style["alpha_factor"],
                linewidth=style["linewidth"],
                point_spans=spans,
            )
        panel.draw(cloud)
