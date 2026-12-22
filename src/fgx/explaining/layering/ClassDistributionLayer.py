"""Class distribution layer: per category, the predicted probability of every class."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fgx.coring import ExplanationContext
from fgx.explaining._shared import categories, feature_kind, study_feature, validate_choice
from fgx.explaining.layering._shared import (
    TWO_CLASSES_NEEDED,
    check_classifier,
    class_colors,
    grouped_class_probabilities,
    raw_data,
)
from fgx.explaining.layering.Layer import Layer
from fgx.explaining.summarizing import FeatureKind
from fgx.visualizing import GroupedDistribution
from fgx.visualizing.elementing.paneling import Panel

DISTRIBUTION_KINDS = ("violin", "box")
"""Shapes of the class distributions."""


class ClassDistributionLayer(Layer):
    """Show, per category of a categorical feature, one distribution per class.

    For each category on the x axis, a cluster of violins or boxes (one per
    class, colored by class) shows the distribution of that class's predicted
    probability over the instances of the category. It uses the model's
    probabilities of the instances themselves, so it needs no locality. The
    categories sit at positions ``0 .. gamma - 1``.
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

    def check(self, context: ExplanationContext) -> None:
        """Raise an error when the layer cannot draw ``context``.

        Args:
            context: An explanation context studying one feature.

        Raises:
            ValueError: If the model is not a classifier or the feature is
                numerical.
        """
        super().check(context)
        check_classifier(type(self).__name__, context)
        if feature_kind(context) is not FeatureKind.CATEGORICAL:
            raise ValueError(
                f"{type(self).__name__} requires a categorical study feature, but "
                f"{study_feature(context)!r} is numerical"
            )

    def default_params(self) -> dict[str, Any]:
        """Return the default style of the distributions.

        Returns:
            ``kind`` (``"violin"`` or ``"box"``), ``palette``, ``alpha``,
            ``show_box`` (a box inside each violin), ``show_outliers`` and
            ``legend``.
        """
        return {
            "kind": "violin",
            "palette": "tab10",
            "alpha": 0.6,
            "show_box": True,
            "show_outliers": False,
            "legend": True,
        }

    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw, per category, one violin or box per class.

        Args:
            context: An explanation context studying one categorical feature.
            panel: The panel to draw on.
            class_selector: Unused: every class is drawn.

        Raises:
            ValueError: If the model is not a classifier with two classes or
                more, the feature is not categorical, or ``kind`` is not
                ``"violin"`` or ``"box"``.
        """
        style = self.style()
        kind = validate_choice("kind", style["kind"], DISTRIBUTION_KINDS)
        raw = raw_data(context)
        if raw.feature is None or raw.probabilities is None:
            raise ValueError(f"{type(self).__name__} {TWO_CLASSES_NEEDED}")
        if feature_kind(context) is not FeatureKind.CATEGORICAL:
            raise ValueError(f"{type(self).__name__} requires a categorical study feature")
        classes = list(raw.probabilities)
        group_labels, data = grouped_class_probabilities(
            raw.feature, raw.probabilities, classes, categories(context)
        )
        panel.draw(
            GroupedDistribution(
                group_labels=group_labels,
                series_labels=[str(name) for name in classes],
                data=data,
                kind=kind,
                colors=class_colors(style["palette"], len(classes)),
                alpha=style["alpha"],
                show_box=bool(style["show_box"]) and kind == "violin",
                show_outliers=style["show_outliers"],
                legend=style["legend"],
            )
        )
