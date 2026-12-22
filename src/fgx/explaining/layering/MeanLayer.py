"""Mean layer: the locality-weighted mean curve (PDP, m-PDP or l-PDP)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.explaining.layering._shared import (
    as_list,
    bin_segments,
    draw_markers,
    explanation_summary,
    feature_positions,
    marginal_spans,
    palette,
    single_point_segments,
)
from fgx.explaining.layering.Layer import Layer
from fgx.explaining.summarizing import FeatureKind
from fgx.visualizing import (
    Color,
    Line,
    LineParameter,
    SegmentedLine,
    WeightedWidthLine,
    WeightedWidthLineParameter,
)
from fgx.visualizing.elementing.paneling import Panel


class MeanLayer(Layer):
    """Draw the locality-weighted mean of the predictions: the PDP of a locality.

    With the ``uniform`` locality it is the PDP, with ``marginal`` the m-PDP and
    with ``kernel`` the l-PDP. Where no instance supports a feature value the
    mean is NaN and drawn as a gap.

    By default the ``kernel`` mean is thinner where its reliability (the
    locality mass) is low, and the ``marginal`` mean is cut into one segment per
    bin. A categorical feature is drawn at positions ``0 .. gamma - 1`` with the
    mean also marked by points. An m-PDP bin holding one grid value is drawn
    flat across the bin (marked by a point when the locality has no bins). The
    color follows the locality (navy for ``uniform``, brown for ``marginal``,
    dark green for ``kernel``).
    """

    def __init__(self, locality: str = "uniform", params: Mapping[str, Any] | None = None) -> None:
        """Store the locality and the params that override the defaults.

        Args:
            locality: Name of the context locality whose mean is drawn.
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
        """Return the default style of the mean curve.

        Returns:
            ``color``, ``linewidth``, ``width_by_reliability`` (the width
            follows the reliability), ``segmented`` (one segment per bin),
            ``categorical_markers`` (mark the mean of every category) and
            ``marker_size`` (area in points^2 of the markers).
        """
        return {
            "color": palette(self._locality)[1],
            "linewidth": 2.5,
            "width_by_reliability": self._locality == "kernel",
            "segmented": self._locality == "marginal",
            "categorical_markers": True,
            "marker_size": 36.0,
        }

    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw the mean curve, then the markers a line alone would not show.

        Args:
            context: An explanation context studying one feature.
            panel: The panel to draw on.
            class_selector: Class of a classifier (by default the second of
                two classes, the first otherwise).

        Raises:
            KeyError: If the context has no locality of the layer's name.
        """
        style = self.style()
        summary = explanation_summary(context, str(self._locality), class_selector)
        x = feature_positions(summary)
        y = np.asarray(summary.pdp_curve().y, dtype=float)
        spans = marginal_spans(context, str(self._locality), x)
        color = Color.from_name(style["color"])
        if style["width_by_reliability"]:
            widths = 0.4 + summary.reliability() * style["linewidth"]
            panel.draw(
                WeightedWidthLine(
                    as_list(x),
                    as_list(y),
                    as_list(widths),
                    WeightedWidthLineParameter(color=color),
                )
            )
        elif style["segmented"]:
            panel.draw(
                SegmentedLine(
                    bin_segments(summary, spans),
                    LineParameter(color=color, linewidth=style["linewidth"]),
                )
            )
        else:
            panel.draw(
                Line(
                    as_list(x), as_list(y), LineParameter(color=color, linewidth=style["linewidth"])
                )
            )
        if summary.feature_kind() is FeatureKind.CATEGORICAL:
            if style["categorical_markers"]:
                draw_markers(x, y, color, style["marker_size"], panel)
        elif style["segmented"] and not style["width_by_reliability"]:
            points_x, points_y = single_point_segments(bin_segments(summary, spans))
            draw_markers(points_x, points_y, color, style["marker_size"], panel)
