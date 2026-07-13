"""Standalone facade for the 3D single-feature distribution-surface study."""

from __future__ import annotations

from typing import Any

import numpy as np
from pandas import DataFrame

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    FeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.summarizing import ExplanationSummary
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
    """

    def __init__(
        self,
        source: ExplanationContext,
        feature: str,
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
            feature: The study-feature name placed on the x axis.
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
        self._feature = feature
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

    def save(self, path: str) -> None:
        """Render (if needed) and persist the figure."""
        self.canvas().save(path)

    def show(self) -> None:
        """Render (if needed) and display the figure."""
        self.canvas().show()

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    def _feature_context(self) -> ExplanationContext:
        """Return a single-study-feature context for ``self._feature``."""
        configuration = self._source.configuration_context
        feature_configuration = self._feature_configuration(configuration)
        single = ConfigurationContext(configuration.base_configuration, [feature_configuration])
        return ExplanationContext(single)

    def _feature_configuration(self, configuration: ConfigurationContext) -> FeatureConfiguration:
        for feature_configuration in configuration.feature_configurations:
            if feature_configuration.study_feature == self._feature:
                return feature_configuration
        dataframe = _dataframe_of(configuration.base_configuration)
        column = dataframe[self._feature].to_numpy()
        if np.issubdtype(np.asarray(column).dtype, np.number):
            return NumericalFeatureConfiguration.from_default(dataframe, self._feature)
        return CategoricalFeatureConfiguration.from_default(dataframe, self._feature)

    def _raw_points(self) -> tuple[np.ndarray, np.ndarray]:
        base = self._source.configuration_context.base_configuration
        dataframe = _dataframe_of(base)
        raw_x = _numeric_column(dataframe[self._feature].to_numpy())
        predictions = base.predict(base.dataset)
        raw_y = np.asarray(predictions[self._class_key(predictions)], dtype=float)
        return raw_x, raw_y

    def _class_key(self, predictions: dict[str, Any]) -> str:
        if self._class_selector is not None and self._class_selector in predictions:
            return str(self._class_selector)
        return next(iter(predictions))

    def _as_scalar(self, explanation: FGXplanation) -> FGXplanation:
        """Reduce a classification explanation to one class; pass through otherwise."""
        sample = explanation.predictions._values.flat[0]
        if not isinstance(sample, dict):
            return explanation
        selector = self._class_selector if self._class_selector is not None else next(iter(sample))
        return explanation.for_class(selector)


def _dataframe_of(base: Any) -> DataFrame:
    dataset = base.dataset
    if isinstance(dataset, DataFrame):
        return dataset
    array = np.asarray(dataset)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return DataFrame(array, columns=base.features())


def _numeric_column(values: np.ndarray) -> np.ndarray:
    if np.issubdtype(np.asarray(values).dtype, np.number):
        return np.asarray(values, dtype=float)
    _, codes = np.unique(values, return_inverse=True)
    return np.asarray(codes, dtype=float)
