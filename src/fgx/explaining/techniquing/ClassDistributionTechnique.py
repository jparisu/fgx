"""Per-category class-probability distribution technique (box/violin)."""

from __future__ import annotations

from typing import Any

from fgx.explaining.summarizing import FeatureKind
from fgx.explaining.techniquing._shared import (
    TWO_CLASSES_NEEDED,
    RenderRequest,
    grouped_class_probabilities,
    merge_params,
    render_plotter,
)
from fgx.explaining.techniquing.Technique import Technique
from fgx.visualizing import Color, GroupedDistributionPlot
from fgx.visualizing.elementing.canvasing import Canvas


class ClassDistributionTechnique(Technique):
    """Show, per category of a categorical feature, one distribution per class.

    For each category value on the x axis, a cluster of box or violin plots (one
    per class, colored by class) shows the distribution of that class's predicted
    probability over the dataset instances belonging to the category. This is the
    categorical, classification-oriented analogue of the continuous class-density
    row: it uses the model's actual per-instance probabilities grouped by
    category, so it does not depend on a locality. The categories sit at
    positions ``0 .. gamma - 1`` in the order of ``RenderRequest.categories``.
    """

    def __init__(self, kind: str = "violin") -> None:
        """Initialize the technique.

        Args:
            kind: ``"violin"`` (default) or ``"box"``.

        Raises:
            ValueError: If ``kind`` is not ``"violin"`` or ``"box"``.
        """
        if kind not in ("violin", "box"):
            raise ValueError(f"Unsupported kind: {kind!r}")
        self._kind = kind

    def locality_name(self) -> str | None:
        """Return ``None``: the technique draws the raw data only.

        Returns:
            ``None``.
        """
        return None

    def default_params(self) -> dict[str, Any]:
        """Return the default render style.

        Returns:
            The style keys and their default values.
        """
        return {
            "palette": "tab10",
            "alpha": 0.6,
            "kind": self._kind,
            "show_box": self._kind == "violin",
            "show_outliers": False,
            "legend": True,
        }

    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Draw, per category, one violin or box per class.

        Args:
            request: The cell's raw feature values and per-class probabilities.
            canvas: Target cell canvas.
            backend: ``"matplotlib"`` or ``"plotly"``.
            params: Optional overrides of :meth:`default_params`.

        Raises:
            ValueError: If the request has no classification data or the study
                feature is not categorical, or the backend is not supported.
        """
        if request.raw_feature is None or request.raw_probabilities is None:
            raise ValueError(f"ClassDistributionTechnique {TWO_CLASSES_NEEDED}")
        if request.feature_kind is not FeatureKind.CATEGORICAL:
            raise ValueError("ClassDistributionTechnique requires a categorical study feature")
        style = merge_params(self.default_params(), params)

        classes = request.classes or list(request.raw_probabilities.keys())
        group_labels, data = grouped_class_probabilities(
            request.raw_feature, request.raw_probabilities, classes, request.categories
        )
        colors = [
            Color.from_palette(style["palette"], index, max(len(classes), 2))
            for index in range(len(classes))
        ]
        plotter = GroupedDistributionPlot(
            group_labels=group_labels,
            series_labels=[str(name) for name in classes],
            data=data,
            kind=style["kind"],
            colors=colors,
            alpha=style["alpha"],
            show_box=style["show_box"],
            show_outliers=style["show_outliers"],
            legend=style["legend"],
        )
        render_plotter(plotter, canvas, backend)
