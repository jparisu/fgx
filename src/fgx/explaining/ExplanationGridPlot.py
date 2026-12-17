"""High-level facade for plotting explanation techniques on a grid."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from numbers import Real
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
from fgx.coring.summarizing import ExplanationSummary, FeatureKind
from fgx.explaining.binding import (
    DatasetDimension,
    FeatureDimension,
    GridBinding,
    PlotDimension,
    TechniqueDimension,
)
from fgx.explaining.binding.GridBinding import Coordinate
from fgx.explaining.FeatureDistributionBox import FeatureDistributionBox
from fgx.explaining.techniquing import RenderRequest, SummarySource, TechniqueRegistry
from fgx.mathing.localiting import Locality
from fgx.mathing.localiting.kerneling import DegeneratedKernel
from fgx.mathing.localiting.marginalizing import BinLimits
from fgx.utilizing.structuring import GenericRegistry
from fgx.visualizing.composing import (
    GridShape,
    MatplotlibFigureBuilder,
    PanelGrid,
    PlotlyFigureBuilder,
)
from fgx.visualizing.elementing.canvasing import Canvas, MatplotlibCanvas

_DEFAULT_TECHNIQUES = ["PDP", "l-PDP", "m-PDP"]
_DEFAULT_DATASET_LABEL = "dataset"

# LaTeX text-font commands -> the matplotlib mathtext font command that draws them.
_TEXT_FONT_COMMANDS = {
    "texttt": "mathtt",
    "textbf": "mathbf",
    "textit": "mathit",
    "textrm": "mathrm",
    "textsf": "mathsf",
}
_TEXT_FONT_OPEN = re.compile(r"\\(" + "|".join(_TEXT_FONT_COMMANDS) + r")\{")
_TEXT_FONT_COMMAND = re.compile(r"\\(" + "|".join(_TEXT_FONT_COMMANDS) + r")\{((?:[^{}\\]|\\.)*)\}")
_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")


class ExplanationGridPlot:
    """Plot explanation techniques over a customizable grid of subplots.

    Rows and columns each bind to a varying dimension (technique, feature, or
    dataset); the remaining dimension must be single-valued. An optional shorter
    distribution row is appended per column. Works on both backends.
    """

    def __init__(
        self,
        source: ExplanationContext | dict[str, Any],
        features: str | Sequence[str],
        techniques: Sequence[str | tuple[str, dict[str, Any]]] | None = None,
        rows: str = "technique",
        cols: str = "feature",
        distribution: bool = True,
        distribution_pdf: bool = False,
        distribution_reliability: bool = False,
        distribution_shared_y: bool = False,
        top_space_factor: float = 0.05,
        rug_size: float = 20.0,
        feature_bins: dict[str, Any] | None = None,
        categorical_features: Sequence[str] | None = None,
        shared_y: bool = True,
        width: float | None = None,
        height: float | None = None,
        class_selector: str | int | None = None,
        backend: str = "matplotlib",
        band_mode: str = "std",
        localities: dict[str, Locality] | None = None,
        registry: GenericRegistry[Any] | None = None,
        axis_font_size: float | None = None,
        legend_font_size: float | None = None,
        axis_labels: Mapping[str, str] | None = None,
        feature_ticks: Mapping[str, Mapping[float, str]] | None = None,
    ) -> None:
        r"""Configure the grid plot.

        Args:
            source: An ``ExplanationContext`` (single dataset), a mapping of
                dataset label to ``ExplanationContext`` (multi-dataset), or a
                mapping of technique name to a pre-generated ``FGXplanation``.
            features: One or more study-feature names.
            techniques: Technique names or ``(name, params)`` pairs; defaults to
                ``["PDP", "l-PDP", "m-PDP"]``.
            rows: Coordinate kind bound to rows (``technique`` / ``feature`` /
                ``dataset``).
            cols: Coordinate kind bound to columns.
            distribution: Whether to add a per-column distribution row.
            distribution_pdf: Overlay a KDE density curve on the distribution row.
                The curve uses the marginal of the ``"kernel"`` locality on the
                studied feature (the same kernel as l-PDP, including a
                ``localities`` override such as a cyclic kernel).
            distribution_reliability: Overlay the l-PDP reliability (K) line on
                the distribution row.
            distribution_shared_y: Give every distribution cell the same y range
                (scaled to the tallest bar across all columns). Only meaningful
                when the columns share a feature (e.g. ``cols="dataset"``); leave
                off when columns are different features. Matplotlib only.
            top_space_factor: Headroom above the tallest distribution bar; the
                tallest bar occupies ``1 - top_space_factor`` of the cell height
                (``0.05`` -> 95%).
            rug_size: Marker size (points^2) of the per-instance rug ticks in the
                distribution row.
            feature_bins: Optional per-feature histogram bin spec (int or edges);
                numerical features default to the marginal Silverman bins.
            categorical_features: Feature names to treat as categorical even when
                numerically encoded (one histogram bar per category, no rug, and
                no reliability line).
            shared_y: Share the y axis across cells of the same main row.
            width: Optional overall figure width in inches.
            height: Optional overall figure height in inches.
            class_selector: Class to plot for classification; first class by
                default.
            backend: ``"matplotlib"`` or ``"plotly"``.
            band_mode: Band mode passed to techniques that draw a band.
            localities: Optional locality objects that override the built-in ones
                (``"uniform"`` / ``"marginal"`` / ``"kernel"``) on every cell, by
                name. Use it to force a fixed binning/bandwidth across columns
                (e.g. one shared ``marginal`` so every column bins the studied
                feature identically) instead of each dataset's own Silverman fit.
            registry: Technique registry; the built-in registry by default.
            axis_font_size: Font size (points) of the axis labels and tick
                numbers of every cell; the backend default when omitted.
            legend_font_size: Font size (points) of the legend text drawn in
                any cell (e.g. the class legends of classification techniques);
                the technique default when omitted. Matplotlib only (the plotly
                grid hides legends).
            axis_labels: Optional text drawn on the axes in place of a row or
                column name (a technique, feature or dataset name), e.g.
                ``{"x1": "$x_1$", "l-PDP-std": "l-PDP ± std"}``. Matplotlib
                mathtext (``$...$``) is supported, plus the LaTeX text-font
                commands ``\texttt{...}``, ``\textbf{...}``, ``\textit{...}``,
                ``\textrm{...}`` and ``\textsf{...}`` (rewritten into mathtext;
                write them in raw strings, ``r"\texttt{...}"``). Names not in the
                mapping keep their own name, so one mapping can serve several
                figures.
            feature_ticks: Optional x ticks per study feature: a mapping of tick
                position to tick text, applied to every cell of that feature's
                column, e.g. ``{"mnth": {1: "Jan", 4: "Apr", 7: "Jul"}}``. It
                replaces the ticks the techniques draw (e.g. the category codes
                of a categorical feature). Features not in the mapping keep their
                ticks. Tick texts accept the same text-font commands as
                ``axis_labels``. Matplotlib only.

        Raises:
            ValueError: If ``axis_font_size`` or ``legend_font_size`` is not
                positive.
            TypeError: If an ``axis_labels`` text is not a string, or a
                ``feature_ticks`` entry is not a mapping of real tick positions
                to string texts.
            ValueError: If an ``axis_labels`` or ``feature_ticks`` text has an
                unclosed text-font command (e.g. ``\texttt{abc``).
        """
        _validate_font_size("axis_font_size", axis_font_size)
        _validate_font_size("legend_font_size", legend_font_size)
        self._axis_labels = _resolve_axis_labels(axis_labels)
        self._feature_ticks = _resolve_feature_ticks(feature_ticks)
        self._backend = backend
        self._registry = registry if registry is not None else TechniqueRegistry
        self._localities = dict(localities) if localities else {}
        self._class_selector = class_selector
        self._band_mode = band_mode
        self._rows_kind = rows
        self._cols_kind = cols

        self._features = [features] if isinstance(features, str) else list(features)
        self._technique_names, self._technique_params = _normalize_techniques(
            techniques if techniques is not None else _DEFAULT_TECHNIQUES
        )
        self._datasets, self._pregenerated = _normalize_source(source)
        self._dataset_labels = list(self._datasets.keys())
        # Pre-generated explanations carry no base dataset, so raw/distribution
        # layers that need the original data are unavailable.
        self._distribution = distribution and self._pregenerated is None
        self._distribution_pdf = distribution_pdf
        self._distribution_reliability = distribution_reliability
        self._distribution_shared_y = distribution_shared_y
        self._top_space_factor = top_space_factor
        self._rug_size = rug_size
        self._feature_bins = feature_bins or {}
        self._categorical_features = set(categorical_features or ())
        self._shared_y = shared_y
        self._width = width
        self._height = height
        self._axis_font_size = axis_font_size
        self._legend_font_size = legend_font_size

        self._explanation_cache: dict[tuple[str, str, str], FGXplanation] = {}
        self._feature_context_cache: dict[tuple[str, str], ExplanationContext] = {}
        self._panel: PanelGrid | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self) -> ExplanationGridPlot:
        """Build the figure and render every cell. Returns ``self``."""
        binding = self._build_binding()
        figsize = None
        if self._width is not None or self._height is not None:
            rows_total = binding.rows() + (1 if self._distribution else 0)
            figsize = (
                self._width if self._width is not None else binding.cols() * 4.0,
                self._height if self._height is not None else rows_total * 2.4,
            )
        col_features = [binding.coordinate(0, col).feature for col in range(binding.cols())]
        shape = GridShape(
            rows=binding.rows(),
            cols=binding.cols(),
            distribution_row=self._distribution,
            shared_y=self._shared_y,
            figsize=figsize,
            col_labels=[self._axis_labels.get(feature, feature) for feature in col_features],
            row_labels=[self._axis_labels.get(label, label) for label in binding.row_labels()],
            axis_font_size=self._axis_font_size,
        )
        panel = self._builder().build(shape)

        for row in range(binding.rows()):
            for col in range(binding.cols()):
                self._render_cell(binding.coordinate(row, col), panel.cell(row, col))

        if self._distribution:
            box = FeatureDistributionBox()
            for col in range(binding.cols()):
                cell = panel.distribution_cell(col)
                if cell is not None:
                    self._render_distribution(binding.coordinate(0, col), cell, box)
            if self._distribution_shared_y:
                self._share_distribution_y(panel, binding.cols())

        self._apply_legend_font_size(panel, binding.rows(), binding.cols())
        self._apply_feature_ticks(panel, binding)
        self._panel = panel
        return self

    def panel(self) -> PanelGrid:
        """Return the built panel grid, rendering first if needed."""
        if self._panel is None:
            self.render()
        assert self._panel is not None
        return self._panel

    def save(self, path: str) -> None:
        """Render (if needed) and persist the figure."""
        self.panel().save(path)

    def show(self) -> None:
        """Render (if needed) and display the figure."""
        self.panel().show()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_cell(self, coord: Coordinate, canvas: Canvas) -> None:
        technique = self._registry.get(coord.technique)
        params = self._technique_params.get(coord.technique)

        if self._pregenerated is not None:
            explanation = self._explanation(coord.technique, coord.dataset, coord.feature, "")
            pregenerated_summary = ExplanationSummary(
                explanation, coord.feature, self._class_selector
            )
            technique.render(
                RenderRequest(
                    summary=pregenerated_summary, feature_kind=pregenerated_summary.feature_kind()
                ),
                canvas,
                self._backend,
                params,
            )
            return

        source = self._make_source(coord.dataset, coord.feature)
        locality = technique.locality_name()
        summary: ExplanationSummary | None = (
            source.summary(locality) if locality is not None else None
        )
        raw_x, raw_y, raw_classes = self._raw_points(coord)
        raw_feature, raw_probabilities = self._raw_class_probabilities(coord)
        request = RenderRequest(
            summary=summary,
            source=source,
            raw_x=raw_x,
            raw_y=raw_y,
            raw_classes=raw_classes,
            classes=self._classes(coord.dataset) or None,
            raw_feature=raw_feature,
            raw_probabilities=raw_probabilities,
            feature_kind=self._feature_kind(coord.dataset, coord.feature),
        )
        technique.render(request, canvas, self._backend, params)

    def _make_source(self, dataset_label: str, feature: str) -> SummarySource:
        def summary_fn(locality: str, class_selector: str | int | None) -> ExplanationSummary:
            explanation = self._explanation("", dataset_label, feature, locality)
            selector = class_selector if class_selector is not None else self._class_selector
            return ExplanationSummary(explanation, feature, selector)

        def classes_fn() -> list[str]:
            return self._classes(dataset_label)

        return SummarySource(summary_fn, classes_fn)

    def _render_distribution(
        self, coord: Coordinate, canvas: Canvas, box: FeatureDistributionBox
    ) -> None:
        dataframe = self._base_dataframe(coord.dataset)
        column = dataframe[coord.feature].to_numpy()
        kind = self._feature_kind(coord.dataset, coord.feature)
        params: dict[str, Any] = {
            "pdf": self._distribution_pdf,
            "bins": self._distribution_bins(coord.dataset, coord.feature, kind),
            "top_space_factor": self._top_space_factor,
            "rug_size": self._rug_size,
        }
        if self._distribution_reliability and kind is FeatureKind.NUMERICAL:
            # The reliability (K) line is a numerical-feature concept; a
            # categorical feature has no continuous locality mass to overlay.
            params["reliability"] = self._reliability_curve(coord.dataset, coord.feature)
        if self._distribution_pdf and kind is FeatureKind.NUMERICAL:
            # Span the KDE line over the studied-feature grid (what the cells
            # above plot), not just where the samples fall.
            grid = np.asarray(
                self._feature_configuration(
                    self._context(coord.dataset).configuration_context, coord.feature
                ).feature_values,
                dtype=float,
            )
            if grid.size:
                params["pdf_range"] = (float(grid.min()), float(grid.max()))
            params["pdf_kernel"] = self._pdf_kernel(coord.dataset, coord.feature)
        box.render(list(column), canvas, self._backend, feature_kind=kind, params=params)

    def _share_distribution_y(self, panel: PanelGrid, cols: int) -> None:
        """Give every distribution cell one common y range (the tallest column).

        Independent auto-scaling rescales each histogram, so a bar of the same
        height means a different count per column. With a shared range (and equal
        N) the columns become directly comparable. Matplotlib only; the range is
        read from the drawn data limits so it covers bars and overlaid curves.
        """
        if self._backend != "matplotlib":
            return
        factor = self._top_space_factor
        axes = [
            cell.ax()
            for col in range(cols)
            if isinstance((cell := panel.distribution_cell(col)), MatplotlibCanvas)
        ]
        if not axes:
            return
        ymax = max(float(ax.dataLim.ymax) for ax in axes)
        if ymax <= 0.0:
            return
        top = ymax / (1.0 - factor) if 0.0 < factor < 1.0 else ymax
        for ax in axes:
            ax.set_ylim(0.0, top)

    def _apply_legend_font_size(self, panel: PanelGrid, rows: int, cols: int) -> None:
        """Resize the legend text of every cell to ``legend_font_size``.

        The techniques draw their legends while the cells render, so the legends
        are resized afterwards. Matplotlib only: the plotly grid hides legends.
        """
        size = self._legend_font_size
        if size is None or self._backend != "matplotlib":
            return
        canvases: list[Canvas | None] = [
            panel.cell(row, col) for row in range(rows) for col in range(cols)
        ]
        canvases += [panel.distribution_cell(col) for col in range(cols)]
        for canvas in canvases:
            if not isinstance(canvas, MatplotlibCanvas):
                continue
            legend = canvas.ax().get_legend()
            if legend is None:
                continue
            for text in legend.get_texts():
                text.set_fontsize(size)
            legend.get_title().set_fontsize(size)

    def _apply_feature_ticks(self, panel: PanelGrid, binding: GridBinding) -> None:
        """Set the ``feature_ticks`` x ticks on every cell of each listed feature.

        The techniques set their own ticks while the cells render (e.g. the
        category codes of a categorical feature), so the ticks are set afterwards.
        Matplotlib only.
        """
        if not self._feature_ticks or self._backend != "matplotlib":
            return
        cells: list[tuple[Canvas | None, str]] = [
            (panel.cell(row, col), binding.coordinate(row, col).feature)
            for row in range(binding.rows())
            for col in range(binding.cols())
        ]
        cells += [
            (panel.distribution_cell(col), binding.coordinate(0, col).feature)
            for col in range(binding.cols())
        ]
        for canvas, feature in cells:
            ticks = self._feature_ticks.get(feature)
            if ticks is not None and isinstance(canvas, MatplotlibCanvas):
                canvas.ax().set_xticks(list(ticks.keys()), list(ticks.values()))

    def _distribution_bins(self, dataset_label: str, feature: str, kind: FeatureKind) -> Any:
        if feature in self._feature_bins:
            return self._feature_bins[feature]
        if kind is not FeatureKind.NUMERICAL:
            return "auto"
        column = self._base_dataframe(dataset_label)[[feature]].to_numpy(dtype=float)
        try:
            return list(BinLimits.from_silverman_bins(column).limits[0])
        except (ValueError, ZeroDivisionError, OverflowError):
            return "auto"

    def _pdf_kernel(self, dataset_label: str, feature: str) -> DegeneratedKernel | None:
        """Return the 1-D kernel of the distribution-row KDE line for ``feature``.

        It is the marginal, on ``feature``'s dimension, of the ``"kernel"``
        locality the l-PDP cells use. ``None`` (library default KDE) when that
        locality is not a kernel.
        """
        registry = self._feature_context(dataset_label, feature).locality_context.registry
        kernel = registry.get("kernel") if registry.contains("kernel") else None
        if not isinstance(kernel, DegeneratedKernel):
            return None
        columns = list(self._base_dataframe(dataset_label).columns)
        return kernel.marginal(columns.index(feature))

    def _reliability_curve(self, dataset_label: str, feature: str) -> tuple[Any, Any]:
        summary = self._make_source(dataset_label, feature).summary("kernel")
        return list(summary.feature_values()), list(summary.reliability())

    def _raw_points(self, coord: Coordinate) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        base = self._context(coord.dataset).configuration_context.base_configuration
        dataframe = self._base_dataframe(coord.dataset)
        raw_x = _numeric_column(dataframe[coord.feature].to_numpy())
        predictions = base.predict(base.dataset)
        raw_y = np.asarray(predictions[self._class_key(predictions)], dtype=float)
        raw_classes = self._predicted_classes(coord.dataset, predictions)
        return raw_x, raw_y, raw_classes

    def _raw_class_probabilities(
        self, coord: Coordinate
    ) -> tuple[np.ndarray | None, dict[str, np.ndarray] | None]:
        """Return the original feature column and per-class probabilities.

        Both are ``None`` for regression; used by categorical class-distribution
        techniques to group predicted probabilities by category.
        """
        classes = self._classes(coord.dataset)
        if not classes:
            return None, None
        base = self._context(coord.dataset).configuration_context.base_configuration
        dataframe = self._base_dataframe(coord.dataset)
        predictions = base.predict(base.dataset)
        probabilities = {name: np.asarray(predictions[name], dtype=float) for name in classes}
        return dataframe[coord.feature].to_numpy(), probabilities

    def _classes(self, dataset_label: str) -> list[str]:
        classes = self._context(dataset_label).configuration_context.base_configuration.classes()
        return list(classes) if len(classes) > 1 else []

    def _predicted_classes(
        self, dataset_label: str, predictions: dict[str, Any]
    ) -> np.ndarray | None:
        classes = self._classes(dataset_label)
        if not classes:
            return None
        matrix = np.column_stack([np.asarray(predictions[name], dtype=float) for name in classes])
        return np.asarray([classes[index] for index in np.argmax(matrix, axis=1)])

    def _feature_kind(self, dataset_label: str, feature: str) -> FeatureKind:
        if feature in self._categorical_features:
            return FeatureKind.CATEGORICAL
        column = self._base_dataframe(dataset_label)[feature].to_numpy()
        if np.issubdtype(np.asarray(column).dtype, np.number):
            return FeatureKind.NUMERICAL
        return FeatureKind.CATEGORICAL

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    def _build_binding(self) -> GridBinding:
        entries = {
            "technique": self._technique_names,
            "feature": self._features,
            "dataset": self._dataset_labels,
        }
        fixed: dict[str, Any] = {}
        for kind, values in entries.items():
            if kind in (self._rows_kind, self._cols_kind):
                continue
            if len(values) != 1:
                raise ValueError(
                    f"{kind!r} has multiple values but is not bound to rows or columns"
                )
            fixed[kind] = values[0]
        row_dimension = self._dimension(self._rows_kind)
        col_dimension = self._dimension(self._cols_kind)
        return GridBinding(row_dimension, col_dimension, fixed)

    def _dimension(self, kind: str) -> PlotDimension:
        if kind == "technique":
            return TechniqueDimension(self._technique_names)
        if kind == "feature":
            return FeatureDimension(self._features)
        if kind == "dataset":
            return DatasetDimension(self._dataset_labels)
        raise ValueError(f"Unknown dimension kind: {kind!r}")

    def _builder(self) -> MatplotlibFigureBuilder | PlotlyFigureBuilder:
        if self._backend == "matplotlib":
            return MatplotlibFigureBuilder()
        if self._backend == "plotly":
            return PlotlyFigureBuilder()
        raise ValueError(f"Unsupported backend: {self._backend!r}")

    def _explanation(
        self, technique_name: str, dataset_label: str, feature: str, locality: str
    ) -> FGXplanation:
        if self._pregenerated is not None:
            if technique_name not in self._pregenerated:
                raise KeyError(f"no pre-generated explanation for technique {technique_name!r}")
            return self._pregenerated[technique_name]
        key = (dataset_label, feature, locality)
        if key not in self._explanation_cache:
            context = self._feature_context(dataset_label, feature)
            self._explanation_cache[key] = context.generate(locality)
        return self._explanation_cache[key]

    def _feature_context(self, dataset_label: str, feature: str) -> ExplanationContext:
        """Return a single-study-feature explanation context for ``feature``.

        A provided context may bundle several study features; each plotted column
        needs an explanation with a single study-feature axis, so a per-feature
        context is derived (and cached) from the shared base configuration.
        """
        key = (dataset_label, feature)
        if key not in self._feature_context_cache:
            configuration = self._context(dataset_label).configuration_context
            feature_configuration = self._feature_configuration(configuration, feature)
            single = ConfigurationContext(configuration.base_configuration, [feature_configuration])
            context = ExplanationContext(single)
            for name, locality in self._localities.items():
                registry = context.locality_context.registry
                if registry.contains(name):
                    registry.remove(name)
                context.locality_context.register(name, locality)
            self._feature_context_cache[key] = context
        return self._feature_context_cache[key]

    def _feature_configuration(
        self, configuration: ConfigurationContext, feature: str
    ) -> FeatureConfiguration:
        for feature_configuration in configuration.feature_configurations:
            if feature_configuration.study_feature == feature:
                return feature_configuration
        dataframe = _dataframe_of(configuration.base_configuration)
        column = dataframe[feature].to_numpy()
        if np.issubdtype(np.asarray(column).dtype, np.number):
            return NumericalFeatureConfiguration.from_default(dataframe, feature)
        return CategoricalFeatureConfiguration.from_default(dataframe, feature)

    def _context(self, dataset_label: str) -> ExplanationContext:
        context = self._datasets.get(dataset_label)
        if context is None:
            raise ValueError(
                "raw-data and distribution layers require an ExplanationContext source"
            )
        return context

    def _class_key(self, predictions: dict[str, Any]) -> str:
        if self._class_selector is not None and self._class_selector in predictions:
            return str(self._class_selector)
        return next(iter(predictions))

    def _base_dataframe(self, dataset_label: str) -> DataFrame:
        base = self._context(dataset_label).configuration_context.base_configuration
        return _dataframe_of(base)


def _validate_font_size(name: str, size: float | None) -> None:
    if size is not None and size <= 0:
        raise ValueError(f"{name} must be positive, got {size!r}")


def _resolve_axis_labels(labels: Mapping[str, str] | None) -> dict[str, str]:
    if labels is None:
        return {}
    for name, text in labels.items():
        if not isinstance(text, str):
            raise TypeError(f"axis_labels[{name!r}] must be a string, got {type(text).__name__}")
    return {
        name: _latex_text_to_mathtext(text, f"axis_labels[{name!r}]")
        for name, text in labels.items()
    }


def _resolve_feature_ticks(
    ticks: Mapping[str, Mapping[float, str]] | None,
) -> dict[str, dict[float, str]]:
    if ticks is None:
        return {}
    resolved: dict[str, dict[float, str]] = {}
    for feature, feature_ticks in ticks.items():
        if not isinstance(feature_ticks, Mapping):
            raise TypeError(f"feature_ticks[{feature!r}] must map tick positions to tick texts")
        for position, text in feature_ticks.items():
            if isinstance(position, bool) or not isinstance(position, Real):
                raise TypeError(
                    f"feature_ticks[{feature!r}] tick positions must be real numbers, "
                    f"got {position!r}"
                )
            if not isinstance(text, str):
                raise TypeError(
                    f"feature_ticks[{feature!r}][{position!r}] must be a string, "
                    f"got {type(text).__name__}"
                )
        resolved[feature] = {
            float(position): _latex_text_to_mathtext(
                text, f"feature_ticks[{feature!r}][{position!r}]"
            )
            for position, text in feature_ticks.items()
        }
    return resolved


def _latex_text_to_mathtext(text: str, name: str) -> str:
    r"""Rewrite LaTeX text-font commands (e.g. ``\texttt{...}``) into mathtext.

    Matplotlib mathtext has no ``\texttt`` / ``\textbf`` / ``\textit`` /
    ``\textrm`` / ``\textsf``, so each becomes its ``\math..`` font command:
    ``$\mathtt{...}$`` outside ``$...$`` and ``\mathtt{...}`` inside it. In the
    argument, bare ``_`` and spaces are escaped and ``-`` stays a hyphen (not a
    minus), so the text prints as typed. Text with an odd number of unescaped
    ``$`` is drawn as plain text by matplotlib, so it is returned unchanged.

    Raises:
        ValueError: If a text-font command is not closed or has nested braces.
    """
    segments = _UNESCAPED_DOLLAR.split(text)
    if len(segments) % 2 == 0:
        return text
    converted: list[str] = []
    for index, segment in enumerate(segments):
        in_math = index % 2 == 1

        def to_mathtext(match: re.Match[str], in_math: bool = in_math) -> str:
            argument = re.sub(r"(?<!\\)_", r"\\_", match.group(2))
            argument = re.sub(r"(?<!\\) ", r"\\ ", argument)
            argument = argument.replace("-", r"\text{-}")
            command = rf"\{_TEXT_FONT_COMMANDS[match.group(1)]}{{{argument}}}"
            return command if in_math else f"${command}$"

        segment = _TEXT_FONT_COMMAND.sub(to_mathtext, segment)
        if _TEXT_FONT_OPEN.search(segment):
            raise ValueError(f"{name} has an unclosed text-font command or nested braces: {text!r}")
        converted.append(segment)
    return "$".join(converted)


def _normalize_techniques(
    techniques: Sequence[str | tuple[str, dict[str, Any]]],
) -> tuple[list[str], dict[str, dict[str, Any] | None]]:
    names: list[str] = []
    params: dict[str, dict[str, Any] | None] = {}
    for entry in techniques:
        if isinstance(entry, tuple):
            name, entry_params = entry
        else:
            name, entry_params = entry, None
        names.append(name)
        params[name] = entry_params
    return names, params


def _normalize_source(
    source: ExplanationContext | dict[str, Any],
) -> tuple[dict[str, ExplanationContext | None], dict[str, FGXplanation] | None]:
    if isinstance(source, ExplanationContext):
        return {_DEFAULT_DATASET_LABEL: source}, None
    if isinstance(source, dict):
        if not source:
            raise ValueError("source mapping must not be empty")
        sample = next(iter(source.values()))
        if isinstance(sample, FGXplanation):
            return {_DEFAULT_DATASET_LABEL: None}, dict(source)
        if isinstance(sample, ExplanationContext):
            return dict(source), None
        raise TypeError("source dict values must be ExplanationContext or FGXplanation")
    raise TypeError("source must be an ExplanationContext or a mapping")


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
