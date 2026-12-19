"""Standalone facade for the 3D single-feature distribution-surface study."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.coring.configuring.PredictionHyperPlane import PredictionHyperPlane
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.summarizing import ExplanationSummary
from fgx.explaining._shared import (
    build_feature_configuration,
    class_key,
    close_figure,
    configured_feature,
    dataframe_of,
    feature_column,
    is_categorical_column,
    studies_only,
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

    When ``source`` studies exactly ``feature`` it is used as is (its feature
    configuration, registered localities and cached predictions); otherwise a
    single-feature context is derived from its base configuration, with the
    source's configuration of the feature when it has one and the library
    default (evenly spaced values over the observed range) otherwise.
    """

    def __init__(
        self,
        source: ExplanationContext,
        feature: str | int,
        technique: str = "l-PDP",
        backend: str = "matplotlib",
        class_selector: str | int | None = None,
        width: float | None = None,
        height: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Configure the surface plot.

        Args:
            source: An ``ExplanationContext`` for the dataset and model.
            feature: The study-feature name placed on the x axis. A column with
                a non-string label, such as the ``0`` of ``DataFrame(array)``, is
                named by its string, ``"0"``; the label itself also works.
            technique: ``"PDP"``, ``"l-PDP"`` or ``"m-PDP"``; default ``"l-PDP"``.
            backend: ``"matplotlib"`` or ``"plotly"``.
            class_selector: Class to plot for classification; first class by
                default.
            width: Optional figure width in inches (matplotlib only).
            height: Optional figure height in inches (matplotlib only).
            params: Optional style overrides for ``FeatureDistributionSurface``.

        Raises:
            ValueError: If ``technique`` is not a known technique name.
        """
        if technique not in _LOCALITY_BY_TECHNIQUE:
            raise ValueError(f"Unknown technique: {technique!r}")
        self._source = source
        self._feature = str(feature)
        self._technique = technique
        self._locality = _LOCALITY_BY_TECHNIQUE[technique]
        self._backend = backend
        self._class_selector = class_selector
        self._width = width
        self._height = height
        self._params = params
        self._builder = SurfaceFigureBuilder()
        self._canvas: Canvas | None = None

    def render(self) -> FeatureDistributionSurfacePlot:
        """Build the 3D scene and render the ridgeline. Returns ``self``."""
        context = self._feature_context()
        explanation = context.generate(self._locality)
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

    def _feature_context(self) -> ExplanationContext:
        """Return a single-study-feature context for ``self._feature``."""
        if studies_only(self._source, self._feature):
            return self._source
        configuration = self._source.configuration_context
        single = ConfigurationContext(
            configuration.base_configuration, [self._feature_configuration()]
        )
        return ExplanationContext(single)

    def _feature_configuration(self) -> FeatureConfiguration:
        """Return the source's configuration of the feature, or the library default."""
        configured = configured_feature(self._source, self._feature)
        if configured is not None:
            return configured
        dataframe = dataframe_of(self._source.configuration_context.base_configuration)
        categorical = is_categorical_column(feature_column(dataframe, self._feature))
        return build_feature_configuration(dataframe, self._feature, categorical=categorical)

    def _raw_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the feature value and cached model response of every instance."""
        base = self._source.configuration_context.base_configuration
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
