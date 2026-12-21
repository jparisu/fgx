"""Standalone facade for the 3D single-feature distribution-surface study."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import BaseConfiguration
from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.coring.configuring.PredictionHyperPlane import PredictionHyperPlane
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.summarizing import ExplanationSummary
from fgx.explaining._shared import (
    build_feature_configuration,
    class_key,
    close_figure,
    dataframe_of,
    feature_column,
    is_categorical_column,
)
from fgx.explaining.surfacing.FeatureDistributionSurface import FeatureDistributionSurface
from fgx.visualizing import SurfaceFigureBuilder
from fgx.visualizing.elementing.canvasing import Canvas

_LOCALITY_BY_TECHNIQUE = {"PDP": "uniform", "l-PDP": "kernel", "m-PDP": "marginal"}


class FeatureDistributionSurfacePlot:
    """Plot the 3D prediction-distribution ridgeline for one study feature.

    x is the study-feature value, y the prediction, z the probability. For the
    chosen technique (``"PDP"`` / ``"l-PDP"`` / ``"m-PDP"``) it generates the
    matching locality, evaluates the per-value prediction distributions, and
    renders the ridgeline with a ground scatter and a dashed locality mean line.
    Works on both backends.

    The plot takes the context of the explanation, which studies exactly the
    feature on the x axis: its feature configuration, localities and cached
    predictions are used as they are. :meth:`from_default` builds it from a
    base configuration and a feature name.
    """

    def __init__(
        self,
        context: ExplanationContext,
        technique: str = "l-PDP",
        backend: str = "matplotlib",
        class_selector: str | int | None = None,
        width: float | None = None,
        height: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Configure the surface plot.

        Args:
            context: The explanation context. It studies exactly one feature,
                placed on the x axis.
            technique: ``"PDP"``, ``"l-PDP"`` or ``"m-PDP"``; default ``"l-PDP"``.
            backend: ``"matplotlib"`` or ``"plotly"``.
            class_selector: Class to plot for classification; first class by
                default.
            width: Optional figure width in inches (matplotlib only).
            height: Optional figure height in inches (matplotlib only).
            params: Optional style overrides for ``FeatureDistributionSurface``.

        Raises:
            TypeError: If ``context`` is not an ``ExplanationContext``.
            ValueError: If ``technique`` is not a known technique name or the
                context does not study exactly one feature.
        """
        if technique not in _LOCALITY_BY_TECHNIQUE:
            raise ValueError(f"Unknown technique: {technique!r}")
        if not isinstance(context, ExplanationContext):
            raise TypeError(f"context must be an ExplanationContext, got {type(context).__name__}")
        studied = context.configuration.features_to_study()
        if len(studied) != 1:
            raise ValueError(f"the context must study exactly one feature, it studies {studied}")
        self._context = context
        self._feature = studied[0]
        self._technique = technique
        self._locality = _LOCALITY_BY_TECHNIQUE[technique]
        self._backend = backend
        self._class_selector = class_selector
        self._width = width
        self._height = height
        self._params = params
        self._builder = SurfaceFigureBuilder()
        self._canvas: Canvas | None = None

    @classmethod
    def from_default(
        cls,
        base: BaseConfiguration,
        feature: str | int | FeatureConfiguration,
        **options: Any,
    ) -> FeatureDistributionSurfacePlot:
        """Build the plot with the default context of one feature.

        The context studies ``feature`` with its default configuration (the
        observed categories of a string, object, ``category`` or boolean column,
        otherwise ``100`` evenly spaced values over the observed range), or with
        the given configuration, and the three default localities.

        Args:
            base: The model and its reference dataset.
            feature: The feature on the x axis: its name, its column label (the
                ``0`` of ``DataFrame(array)`` is named ``"0"``), or a
                ``FeatureConfiguration`` to choose the grid.
            **options: Every other argument of the constructor (``technique``,
                ``backend``, ...).

        Returns:
            The surface plot.

        Raises:
            KeyError: If ``feature`` is not a column of the dataset.
            ValueError: If the column does not suit its configuration, or the
                constructor rejects ``options``.
        """
        configuration = feature
        if not isinstance(configuration, FeatureConfiguration):
            name = str(feature)
            dataframe = dataframe_of(base)
            categorical = is_categorical_column(feature_column(dataframe, name))
            configuration = build_feature_configuration(dataframe, name, categorical=categorical)
        context = ExplanationContext(ExplanationConfiguration(base, [configuration]))
        return cls(context, **options)

    def render(self) -> FeatureDistributionSurfacePlot:
        """Build the 3D scene and render the ridgeline. Returns ``self``."""
        explanation = self._context.generate(self._locality)
        summary = ExplanationSummary(explanation, self._feature, self._class_selector)
        scalar = self._as_scalar(explanation)
        raw_x, raw_y = self._raw_points()

        figsize = None
        if self._width is not None or self._height is not None:
            figsize = (self._width or 8.0, self._height or 6.0)
        canvas = self._builder.build(self._backend, figsize=figsize)
        self._builder.set_labels(canvas, self._backend, self._feature, "prediction", "probability")
        self._builder.set_title(canvas, self._backend, self._technique)

        FeatureDistributionSurface().render(
            scalar, summary, raw_x, raw_y, canvas, self._backend, self._params
        )
        self._canvas = canvas
        return self

    def canvas(self) -> Canvas:
        """Return the rendered canvas, rendering first if needed."""
        if self._canvas is None:
            self.render()
        assert self._canvas is not None
        return self._canvas

    def save(self, path: str | os.PathLike[str]) -> None:
        """Render (if needed) and persist the figure.

        Args:
            path: Destination file path; its suffix selects the format.
        """
        self.canvas().save(path)

    def to_bytes(self, format: str = "png", **kwargs: Any) -> bytes:
        """Render (if needed) and encode the figure in memory.

        Args:
            format: Export format (see the backend canvas ``to_bytes``).
            **kwargs: Backend export options.

        Returns:
            The encoded figure.
        """
        return self.canvas().to_bytes(format, **kwargs)

    def show(self) -> None:
        """Render (if needed) and display the figure."""
        self.canvas().show()

    def close(self) -> None:
        """Close the matplotlib figure, freeing its memory.

        Call it after :meth:`save` when drawing many figures in a loop. Later
        calls that need the figure draw it again. Nothing happens on the plotly
        backend or before the figure is drawn.
        """
        if self._canvas is not None and close_figure(self._canvas):
            self._canvas = None

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    def _raw_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the feature value and cached model response of every instance."""
        base = self._context.configuration.base_configuration
        dataframe = dataframe_of(base)
        raw_x = _numeric_column(feature_column(dataframe, self._feature).to_numpy())
        predictions = base.get_real_predictions()
        raw_y = np.asarray(predictions[class_key(list(predictions), self._class_selector)])
        return raw_x, raw_y.astype(float)

    def _as_scalar(self, explanation: FGXplanation) -> FGXplanation:
        """Reduce a classification explanation to one class; pass through otherwise."""
        predictions = explanation.predictions
        if isinstance(predictions, PredictionHyperPlane):
            class_names = predictions.class_names()
        else:
            sample = predictions._values.flat[0]
            if not isinstance(sample, dict):
                return explanation
            class_names = list(sample)
        selector = self._class_selector if self._class_selector is not None else class_names[0]
        return explanation.for_class(selector)


def _numeric_column(values: np.ndarray) -> np.ndarray:
    """Return a numeric column as floats, and other values as sorted category codes."""
    if np.issubdtype(np.asarray(values).dtype, np.number):
        return np.asarray(values, dtype=float)
    _, codes = np.unique(values, return_inverse=True)
    return np.asarray(codes, dtype=float)
