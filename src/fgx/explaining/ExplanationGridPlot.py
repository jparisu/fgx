"""High-level facade for plotting explanation techniques on a grid."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pandas import DataFrame

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import BaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    FeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.PredictionHyperPlane import PredictionHyperPlane
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.summarizing import ExplanationSummary, FeatureKind
from fgx.explaining._shared import (
    BACKENDS,
    BAND_MODES,
    DIMENSION_KINDS,
    RawData,
    build_feature_configuration,
    category_label,
    category_positions,
    class_key,
    close_figure,
    configured_feature,
    copy_with_localities,
    dataframe_of,
    feature_column,
    infer_feature_kind,
    is_categorical_column,
    keys_as_names,
    matplotlib_axes,
    matplotlib_panel_labels,
    normalize_features,
    normalize_source,
    normalize_techniques,
    panel_letter,
    place_plotly_legend,
    plotly_column_titles,
    plotly_panel_labels,
    replace_localities,
    resize_legend,
    resolve_axis_labels,
    resolve_categorical_smoothing,
    resolve_column_titles,
    resolve_cyclic_features,
    resolve_feature_limits,
    resolve_feature_ticks,
    resolve_index,
    resolve_legend_cell,
    resolve_localities,
    resolve_panel_labels,
    set_x_ticks,
    share_distribution_y_matplotlib,
    share_distribution_y_plotly,
    single_matplotlib_legend,
    studies_only,
    style_cell_axes,
    validate_bandwidth_factor,
    validate_choice,
    validate_class_selector,
    validate_features,
    validate_font_size,
    validate_grid_size,
    validate_technique_params,
    validate_techniques,
)
from fgx.explaining.binding import (
    DatasetDimension,
    FeatureDimension,
    GridBinding,
    PlotDimension,
    TechniqueDimension,
)
from fgx.explaining.binding.GridBinding import Coordinate
from fgx.explaining.FeatureDistributionBox import FeatureDistributionBox
from fgx.explaining.techniquing import RenderRequest, SummarySource, Technique, TechniqueRegistry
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
from fgx.visualizing.elementing.canvasing import Canvas, MatplotlibCanvas, PlotlyCanvas

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from plotly.graph_objects import Figure as PlotlyFigure

_DEFAULT_TECHNIQUES = ["PDP", "l-PDP", "m-PDP"]
_RELIABILITY_UNITS = ("auto", "count", "relative")
"""Units of the distribution-row normalization-factor line (``reliability_units``)."""
_CELL_WIDTH = 4.0
"""Default width (inches) of one column."""
_CELL_HEIGHT = 2.4
"""Default height (inches) of one main row."""
_DISTRIBUTION_HEIGHT = 0.35
"""Relative height of the distribution row (as the figure builders draw it)."""
_PLOTLY_TITLE_SIZE = 16.0
"""Plotly font size of column titles and panel labels (plotly's subplot-title size)."""

_FeatureKey = tuple[str, str]
_SummaryKey = tuple[str, str, str, str | int | None]


class ExplanationGridPlot:
    """Plot explanation techniques over a customizable grid of subplots.

    Rows and columns each bind to a varying dimension (technique, feature, or
    dataset); the remaining dimension must be single-valued. An optional shorter
    distribution row is appended per column. Works on both backends.

    Every cell explains one study feature ``x_S`` (``|S| = 1``). For each
    ``(dataset, feature)`` the plot uses a single-feature explanation context:

    - when the source context studies exactly that feature, the source context
      itself (its feature configuration, registered localities and cached
      predictions); with ``localities`` overrides, a copy sharing its
      predictions;
    - when the source context studies several features including this one, a
      context with the source's configuration of the feature and the built-in
      localities over that one feature;
    - otherwise a context with a default configuration: the observed
      categories for a categorical feature (``categorical_features``, or a
      string / object / ``category`` / boolean column), and ``grid_size``
      evenly spaced values over the observed range for a numerical feature
      (cyclic with the period in ``cyclic_features``, with the l-PDP base
      ``kernel`` and ``bandwidth_factor``).

    Where no instance supports a feature value (an empty m-PDP bin, a kernel
    weight of exactly zero) the explanation is NaN and every technique draws a
    gap there.
    """

    def __init__(
        self,
        source: ExplanationContext | Mapping[str, Any],
        features: str | int | Sequence[str | int],
        techniques: str | Sequence[str | tuple[str, dict[str, Any]]] | None = None,
        rows: str = "technique",
        cols: str = "feature",
        distribution: bool = True,
        distribution_pdf: bool = False,
        distribution_reliability: bool = False,
        distribution_shared_y: bool = False,
        top_space_factor: float = 0.05,
        rug_size: float = 20.0,
        feature_bins: dict[str, Any] | None = None,
        categorical_features: str | int | Sequence[str | int] | None = None,
        shared_y: bool | str = True,
        width: float | None = None,
        height: float | None = None,
        class_selector: str | int | None = None,
        backend: str = "matplotlib",
        band_mode: str = "std",
        localities: Mapping[str, Locality | Mapping[str, Locality]] | None = None,
        registry: GenericRegistry[Any] | None = None,
        axis_font_size: float | None = None,
        legend_font_size: float | None = None,
        axis_labels: Mapping[str, str] | None = None,
        feature_ticks: Mapping[str, Mapping[float, str]] | None = None,
        *,
        cyclic_features: Mapping[str, float] | None = None,
        categorical_smoothing: float | Mapping[str, float] | None = None,
        grid_size: int = 100,
        kernel: str = "gaussian",
        bandwidth_factor: float = 1.0,
        panel_labels: bool | Sequence[str] = False,
        column_titles: Sequence[str] | None = None,
        title_font_size: float | None = None,
        legend_cell: tuple[int, int] | str | None = "auto",
        reliability_units: str = "auto",
        feature_limits: Mapping[str, tuple[float, float]] | None = None,
        show_ticks: bool = True,
        panel_label_font_size: float | None = None,
    ) -> None:
        r"""Configure the grid plot.

        Args:
            source: An ``ExplanationContext`` (single dataset), a mapping of
                dataset label to ``ExplanationContext`` (multi-dataset), or a
                mapping of technique name to a pre-generated ``FGXplanation``.
            features: One or more study-feature names. A column with a
                non-string label, such as the ``0`` of ``DataFrame(array)``, is
                named by its string, ``"0"``; the label itself also works here.
            techniques: One technique name, or technique names and
                ``(name, params)`` pairs; defaults to
                ``["PDP", "l-PDP", "m-PDP"]``. The params of a technique are
                names of its ``default_params()``.
            rows: Coordinate kind bound to rows (``technique`` / ``feature`` /
                ``dataset``).
            cols: Coordinate kind bound to columns.
            distribution: Whether to add a per-column distribution row.
            distribution_pdf: Overlay a KDE density curve on the distribution row.
                The curve uses the ``"kernel"`` locality of the cell's feature
                (the same kernel as l-PDP, including a ``localities`` override
                such as a cyclic kernel).
            distribution_reliability: Overlay the l-PDP normalization factor
                ``K_{x_S} = sum_i K(x_S, x_S^(i))`` (paper Eq. (7)) on the
                distribution row of a numerical feature, in the units chosen by
                ``reliability_units``.
            distribution_shared_y: Give every distribution cell the same y range
                (scaled to the tallest bar across all columns). Only meaningful
                when the columns share a feature (e.g. ``cols="dataset"``); leave
                off when columns are different features.
            top_space_factor: Headroom above the tallest distribution bar; the
                tallest bar occupies ``1 - top_space_factor`` of the cell height
                (``0.05`` -> 95%).
            rug_size: Marker size (points^2) of the per-instance rug ticks in the
                distribution row.
            feature_bins: Optional per-feature histogram bin spec (int or edges);
                numerical features default to the marginal Silverman bins.
            categorical_features: Features to treat as categorical even when
                numerically encoded. A feature the source does not configure
                studies its observed categories
                (``CategoricalFeatureConfiguration``). String, object,
                ``category`` and boolean columns are categorical anyway. A
                categorical feature is drawn at x positions ``0 .. gamma - 1``
                with the category names as ticks, one histogram bar per category,
                no rug and no reliability line.
            shared_y: Share the y axis across cells of the same main row;
                ``"all"`` gives every main cell one y range, so the rows read
                on the same scale. The distribution row keeps its own.
            width: Optional overall figure width in inches.
            height: Optional overall figure height in inches.
            class_selector: Class to plot for classification (a class name or
                its position); first class by default. The row label of a
                technique that draws one class names it, e.g. ``"PDP: P(yes)"``,
                unless ``axis_labels`` gives that row's text.
            backend: ``"matplotlib"`` or ``"plotly"``.
            band_mode: Band mode (``"std"`` or ``"minmax"``) of the techniques
                that draw a band, unless their own params set ``band_mode``.
            localities: Localities that replace the registered ones
                (``"uniform"`` / ``"marginal"`` / ``"kernel"`` or new names) by
                name. ``{name: Locality}`` applies to every feature and
                ``{feature: {name: Locality}}`` to one feature (both forms may be
                mixed; per-feature entries win). Every cell explains one feature,
                so the localities must be one-dimensional. Use it to force a
                fixed binning/bandwidth across columns (e.g. one shared
                ``marginal`` so every column bins the studied feature
                identically) instead of each dataset's own Silverman fit.
            registry: Technique registry; the built-in registry by default.
            axis_font_size: Font size (points) of the axis labels and tick
                numbers of every cell; the backend default when omitted.
            legend_font_size: Font size (points) of the legend text (e.g. the
                class legends of classification techniques); the technique or
                backend default when omitted.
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
                replaces the ticks the techniques draw (e.g. the category names
                of a categorical feature, whose positions are ``0 .. gamma -
                1``). Features not in the mapping keep their ticks. Tick texts
                accept the same text-font commands as ``axis_labels``.
            cyclic_features: Period of each cyclic numerical feature, e.g.
                ``{"mnth": 12}``: its kernel distance wraps around the period
                (December and January are one month apart). Applies to features
                the source does not configure.
            categorical_smoothing: Aitchison-Aitken ``lambda`` of the categorical
                kernel (paper Eq. (10)) for every categorical feature (a number)
                or per feature (a mapping); ``0`` keeps only the same category,
                ``(gamma - 1) / gamma`` weighs every category alike (the PDP).
                The library default (``0.1``) when omitted. Applies to features
                the source does not configure. It weights the l-PDP / l-ICE of
                the feature and the ``l-PDP-class`` violins (which are
                weighted by default, as in the paper).
            grid_size: Number of evenly spaced grid values of a numerical
                feature the source does not configure.
            kernel: Base kernel of the l-PDP ``"kernel"`` locality of a
                numerical feature the source does not configure: one of
                ``"gaussian"`` (the paper's normalized Gaussian, default),
                ``"epanechnikov"``, ``"triangular"`` and ``"uniform"`` (see
                :attr:`NumericalFeatureConfiguration.KERNELS`). Cyclic and
                categorical features keep their wrappers around it. Bounded
                kernels give no weight beyond the bandwidth, so the l-PDP has
                gaps where no instance is that close.
            bandwidth_factor: Positive factor applied to the Silverman width
                ``h`` of the l-PDP kernel of a numerical feature the source does
                not configure (``H`` is multiplied by its square); ``1.0``
                (default) keeps the paper's bandwidth, larger values smooth
                more.
            panel_labels: ``True`` to replace the row labels by panel letters
                ``a)``, ``b)``, ... (the distribution row included), or one text
                per rendered row. ``False`` (default) keeps the row labels.
            column_titles: Optional title over each column, one per column.
            title_font_size: Font size (points) of the column titles and panel
                labels; the backend title size when omitted.
            panel_label_font_size: Font size (points) of the panel labels, when
                they should differ from ``title_font_size``.
            legend_cell: ``(row, col)`` of a main cell that holds the only legend
                (negative indices count from the end): the labelled series of
                every cell (e.g. the classes) are listed once there and the
                per-cell legends are removed. ``"auto"`` (default) uses the
                top-right cell ``(0, -1)``; nothing is drawn when no technique
                labels a series. ``None`` keeps each technique's own legend.
            reliability_units: Units of the ``distribution_reliability`` line.
                ``"count"``: the absolute ``K_{x_S}``, which with a kernel is
                ``K ~= N p(x_S)``, drawn in the units of the bars: the expected
                count of a bin (``K`` times the bin width), or a density
                (``K / N``) with ``distribution_pdf``. It needs the ``"kernel"``
                locality to be a kernel (it is by default). ``"relative"``:
                ``K / max K``, drawn with its peak at the tallest bar. ``"auto"``
                (default): ``"count"`` when the ``"kernel"`` locality is a kernel,
                ``"relative"`` otherwise (e.g. a ``localities`` override with
                bins).
            feature_limits: Optional x range per study feature,
                ``{feature: (low, high)}``, applied to every cell of that
                feature's column (the distribution cell included).
            show_ticks: ``False`` removes the tick marks and numbers of every
                cell, for figures read by their shapes.

        Raises:
            TypeError: If a text, tick, period, smoothing, locality, panel label,
                column title, legend cell, class selector, technique params or
                ``grid_size`` has the wrong type, or ``source`` is not a
                supported source.
            ValueError: If a font size is not positive, a text has an unclosed
                text-font command, ``backend`` / ``band_mode`` / ``rows`` /
                ``cols`` is not supported, ``features`` or ``techniques`` is
                empty, a feature, technique or technique param is unknown, a
                period or smoothing is out of range, a feature is both cyclic
                and categorical, a locality is not one-dimensional,
                ``grid_size`` is below 2, ``kernel`` or ``reliability_units``
                is unknown, ``bandwidth_factor`` is not positive, or the panel
                labels, column titles or legend cell do not match the grid.
        """
        validate_font_size("axis_font_size", axis_font_size)
        validate_font_size("legend_font_size", legend_font_size)
        validate_font_size("title_font_size", title_font_size)
        validate_font_size("panel_label_font_size", panel_label_font_size)
        if shared_y not in (True, False, "all"):
            raise ValueError(f"shared_y must be True, False or 'all', got {shared_y!r}")
        self._feature_limits = resolve_feature_limits(keys_as_names(feature_limits))
        self._show_ticks = bool(show_ticks)
        self._panel_label_font_size = panel_label_font_size
        self._axis_labels = resolve_axis_labels(keys_as_names(axis_labels))
        self._feature_ticks = resolve_feature_ticks(keys_as_names(feature_ticks))
        self._backend = validate_choice("backend", backend, BACKENDS)
        self._band_mode = validate_choice("band_mode", band_mode, BAND_MODES)
        self._rows_kind = validate_choice("rows", rows, DIMENSION_KINDS)
        self._cols_kind = validate_choice("cols", cols, DIMENSION_KINDS)
        self._registry = registry if registry is not None else TechniqueRegistry
        self._shared_localities, self._feature_localities = resolve_localities(localities)
        self._class_selector = class_selector
        self._grid_size = validate_grid_size(grid_size)
        self._kernel = validate_choice("kernel", kernel, NumericalFeatureConfiguration.KERNELS)
        self._bandwidth_factor = validate_bandwidth_factor(bandwidth_factor)
        self._reliability_units = validate_choice(
            "reliability_units", reliability_units, _RELIABILITY_UNITS
        )
        self._periods = resolve_cyclic_features(keys_as_names(cyclic_features))
        self._smoothing, self._feature_smoothing = resolve_categorical_smoothing(
            keys_as_names(categorical_smoothing)
        )

        self._features = normalize_features(features)
        self._technique_names, self._technique_params = normalize_techniques(
            techniques if techniques is not None else _DEFAULT_TECHNIQUES
        )
        self._datasets, self._pregenerated = normalize_source(source)
        self._dataset_labels = list(self._datasets.keys())
        # Pre-generated explanations carry no base dataset, so raw/distribution
        # layers that need the original data are unavailable.
        self._distribution = distribution and self._pregenerated is None
        self._distribution_pdf = distribution_pdf
        self._distribution_reliability = distribution_reliability
        self._distribution_shared_y = distribution_shared_y
        self._top_space_factor = top_space_factor
        self._rug_size = rug_size
        self._feature_bins = keys_as_names(feature_bins or {})
        self._categorical_features = set(normalize_features(categorical_features, allow_empty=True))
        self._shared_y = shared_y
        self._width = width
        self._height = height
        self._axis_font_size = axis_font_size
        self._legend_font_size = legend_font_size
        self._title_font_size = title_font_size
        self._panel_labels = self._resolve_panel_labels(resolve_panel_labels(panel_labels))
        self._column_titles = self._resolve_column_titles(resolve_column_titles(column_titles))
        self._legend_cell = self._resolve_legend_cell(resolve_legend_cell(legend_cell))
        self._validate_names()

        self._explanation_cache: dict[tuple[str, str, str], FGXplanation] = {}
        self._feature_context_cache: dict[_FeatureKey, ExplanationContext] = {}
        self._feature_configuration_cache: dict[_FeatureKey, FeatureConfiguration] = {}
        self._summary_cache: dict[_SummaryKey, ExplanationSummary] = {}
        self._raw_cache: dict[_FeatureKey, RawData] = {}
        self._panel: PanelGrid | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self) -> ExplanationGridPlot:
        """Build the figure and render every cell.

        On the plotly backend the cells are merged into the final figure here,
        so later changes to the cell canvases of :meth:`panel` do not reach it;
        change :attr:`figure` instead.

        Returns:
            ``self``.

        Raises:
            ValueError: If more than the two bound dimensions vary, the class
                selector names no class of a model, a feature cannot get its
                configuration (e.g. a categorical feature in ``cyclic_features``,
                or a smoothing above ``(gamma - 1) / gamma``), or
                ``reliability_units="count"`` draws the line of a numerical
                feature whose ``"kernel"`` locality is not a kernel.
            ImportError: If the plotly backend is selected without plotly.
        """
        binding = self._build_binding()
        self._validate_class_selector()
        panel = self._builder().build(self._grid_shape(binding))
        for row in range(binding.rows()):
            for col in range(binding.cols()):
                self._render_cell(binding.coordinate(row, col), panel.cell(row, col))
        if self._distribution:
            box = FeatureDistributionBox()
            for col in range(binding.cols()):
                cell = panel.distribution_cell(col)
                if cell is not None:
                    self._render_distribution(binding.coordinate(0, col), cell, box)
        self._apply_ticks(panel, binding)
        self._apply_axis_style(panel, binding)
        if self._backend == "matplotlib":
            self._finish_matplotlib(panel, binding)
        else:
            self._finish_plotly(panel, binding)
        self._panel = panel
        return self

    def panel(self) -> PanelGrid:
        """Return the built panel grid, rendering first if needed.

        Returns:
            The grid of cell canvases.
        """
        if self._panel is None:
            self.render()
        assert self._panel is not None
        return self._panel

    @property
    def figure(self) -> Figure | PlotlyFigure:
        """Return the backend figure, rendering first if needed.

        Returns:
            The ``matplotlib.figure.Figure`` or the ``plotly.graph_objects.Figure``.
        """
        canvas = self.panel().canvas()
        if isinstance(canvas, MatplotlibCanvas):
            return canvas.figure()
        assert isinstance(canvas, PlotlyCanvas)
        return canvas.fig()

    def save(self, path: str | os.PathLike[str]) -> None:
        """Render (if needed) and write the figure to a file.

        Args:
            path: Destination file path; its suffix selects the format (e.g.
                ``.png``, ``.svg``, ``.pdf``; ``.html`` / ``.json`` on plotly).
        """
        self.panel().save(path)

    def to_bytes(self, format: str = "png", **kwargs: Any) -> bytes:
        """Render (if needed) and encode the figure in memory.

        Args:
            format: ``"png"`` (default), ``"svg"``, ``"pdf"``, ``"jpg"``, ... on
                matplotlib; ``"html"``, ``"json"`` or an image format (which
                needs kaleido) on plotly. Case-insensitive.
            **kwargs: Backend export options (e.g. ``dpi`` on matplotlib,
                ``include_plotlyjs="cdn"`` on plotly).

        Returns:
            The encoded figure.

        Raises:
            ValueError: If the backend cannot write ``format``.
            ImportError: If a plotly image format is requested without kaleido.
        """
        return self.panel().to_bytes(format, **kwargs)

    def show(self) -> None:
        """Render (if needed) and display the figure."""
        self.panel().show()

    def close(self) -> None:
        """Close the matplotlib figure, freeing its memory.

        Call it after :meth:`save` when drawing many figures in a loop. Later
        calls that need the figure draw it again. Nothing happens on the plotly
        backend or before the figure is drawn.
        """
        if self._panel is not None and close_figure(self._panel.canvas()):
            self._panel = None

    # ------------------------------------------------------------------
    # Option validation
    # ------------------------------------------------------------------

    def _entries(self, kind: str) -> list[str]:
        """Return the entries of a coordinate kind (techniques, features or datasets)."""
        return {
            "technique": self._technique_names,
            "feature": self._features,
            "dataset": self._dataset_labels,
        }[kind]

    def _resolve_panel_labels(self, labels: bool | list[str]) -> list[str] | None:
        """Return one panel text per rendered row, or ``None`` when disabled."""
        if labels is False:
            return None
        count = len(self._entries(self._rows_kind)) + (1 if self._distribution else 0)
        if labels is True:
            return [panel_letter(index) for index in range(count)]
        if len(labels) != count:
            raise ValueError(f"panel_labels needs {count} texts (one per row), got {len(labels)}")
        return labels

    def _resolve_column_titles(self, titles: list[str] | None) -> list[str] | None:
        """Return the column titles after checking there is one per column."""
        count = len(self._entries(self._cols_kind))
        if titles is not None and len(titles) != count:
            raise ValueError(f"column_titles needs {count} titles, got {len(titles)}")
        return titles

    def _resolve_legend_cell(self, cell: tuple[int, int] | None) -> tuple[int, int] | None:
        """Return the legend cell with non-negative indices."""
        if cell is None:
            return None
        rows = len(self._entries(self._rows_kind))
        cols = len(self._entries(self._cols_kind))
        return resolve_index(cell[0], rows, "legend_cell row"), resolve_index(
            cell[1], cols, "legend_cell col"
        )

    def _validate_names(self) -> None:
        """Raise when a technique, feature or feature option names nothing known."""
        validate_techniques(self._technique_names, self._registry)
        validate_technique_params(self._technique_params, self._registry)
        validate_features(self._features, self._datasets, self._pregenerated)
        both = sorted(set(self._periods) & self._categorical_features)
        if both:
            raise ValueError(f"feature(s) {both} cannot be both cyclic and categorical")

    def _validate_class_selector(self) -> None:
        """Raise when the class selector names no class of a dataset's model."""
        if self._class_selector is None or self._pregenerated is not None:
            return
        for label in self._dataset_labels:
            validate_class_selector(self._class_selector, self._base(label).classes())

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _grid_shape(self, binding: GridBinding) -> GridShape:
        """Return the grid description: sizes, sharing and axis labels."""
        col_features = [binding.coordinate(0, col).feature for col in range(binding.cols())]
        row_labels = None
        if self._panel_labels is None:
            row_labels = [self._row_label(binding, row) for row in range(binding.rows())]
        return GridShape(
            rows=binding.rows(),
            cols=binding.cols(),
            distribution_row=self._distribution,
            shared_y=self._shared_y,
            figsize=self._figsize(binding),
            col_labels=[self._axis_labels.get(feature, feature) for feature in col_features],
            row_labels=row_labels,
            axis_font_size=self._axis_font_size,
        )

    def _row_label(self, binding: GridBinding, row: int) -> str:
        """Return the label of a main row.

        The ``axis_labels`` text when given; otherwise the row name, followed
        by ``: P(<class>)`` when every cell of the row draws that one class of
        a classifier (e.g. ``"PDP: P(yes)"``).
        """
        label = binding.row_labels()[row]
        if label in self._axis_labels:
            return self._axis_labels[label]
        drawn = {self._drawn_class(binding.coordinate(row, col)) for col in range(binding.cols())}
        if len(drawn) != 1 or None in drawn:
            return label
        name = str(drawn.pop())
        if self._backend == "matplotlib":
            name = name.replace("$", r"\$")  # a '$' would start matplotlib mathtext
        return f"{label}: P({name})"

    def _drawn_class(self, coord: Coordinate) -> str | None:
        """Return the class a cell draws, when its technique draws one class of a classifier."""
        if not self._registry.get(coord.technique).draws_one_class():
            return None
        classes = self._cell_classes(coord)
        return class_key(classes, self._class_selector) if classes else None

    def _cell_classes(self, coord: Coordinate) -> list[str]:
        """Return the class names of a cell's model (empty for regression)."""
        if self._pregenerated is None:
            return self._classes(coord.dataset)
        explanation = self._pregenerated.get(coord.technique)
        if explanation is None:
            return []
        predictions = explanation.predictions
        if isinstance(predictions, PredictionHyperPlane):
            names = predictions.class_names()
            return list(names) if len(names) > 1 else []
        first = predictions.get(*([0] * predictions.dim()))
        return list(first) if isinstance(first, dict) and len(first) > 1 else []

    def _figsize(self, binding: GridBinding) -> tuple[float, float] | None:
        """Return the figure size in inches.

        Without ``width`` and ``height`` matplotlib keeps its builder default;
        plotly gets the same size (``4 x 2.4`` inches per main cell), so each
        cell keeps a usable size however many rows the grid has.
        """
        if self._width is None and self._height is None:
            if self._backend == "matplotlib":
                return None
            rows = binding.rows() + (_DISTRIBUTION_HEIGHT if self._distribution else 0.0)
            return binding.cols() * _CELL_WIDTH, rows * _CELL_HEIGHT
        rows_total = binding.rows() + (1 if self._distribution else 0)
        return (
            self._width if self._width is not None else binding.cols() * _CELL_WIDTH,
            self._height if self._height is not None else rows_total * _CELL_HEIGHT,
        )

    def _render_cell(self, coord: Coordinate, canvas: Canvas) -> None:
        """Render one main cell with its technique."""
        technique = self._registry.get(coord.technique)
        params = self._cell_params(technique, coord.technique)
        kind = self._feature_kind(coord.dataset, coord.feature)
        if self._pregenerated is not None:
            explanation = self._explanation(coord.technique, coord.dataset, coord.feature, "")
            summary = ExplanationSummary(
                explanation, coord.feature, self._class_selector, feature_kind=kind
            )
            categories = None
            if kind is FeatureKind.CATEGORICAL:
                categories = list(summary.feature_values())
            request = RenderRequest(summary=summary, feature_kind=kind, categories=categories)
            technique.render(request, canvas, self._backend, params)
            return
        technique.render(self._request(coord, technique, kind), canvas, self._backend, params)

    def _cell_params(self, technique: Technique, name: str) -> dict[str, Any] | None:
        """Return a cell's technique params, with the grid ``band_mode`` as default."""
        params = dict(self._technique_params.get(name) or {})
        if "band_mode" in technique.default_params():
            params.setdefault("band_mode", self._band_mode)
        return params or None

    def _request(self, coord: Coordinate, technique: Technique, kind: FeatureKind) -> RenderRequest:
        """Return everything a technique may need to render one cell."""
        source = self._make_source(coord.dataset, coord.feature)
        locality = technique.locality_name()
        raw = self._raw_data(coord.dataset, coord.feature)
        categorical = kind is FeatureKind.CATEGORICAL
        return RenderRequest(
            summary=source.summary(locality) if locality is not None else None,
            source=source,
            raw_x=raw.x,
            raw_y=raw.y,
            raw_classes=raw.classes,
            classes=self._classes(coord.dataset) or None,
            raw_feature=raw.feature,
            raw_probabilities=raw.probabilities,
            feature_kind=kind,
            categories=self._categories(coord.dataset, coord.feature) if categorical else None,
        )

    def _make_source(self, dataset_label: str, feature: str) -> SummarySource:
        """Return the lazy, cached summary provider of one ``(dataset, feature)``."""

        def summary_fn(locality: str, class_selector: str | int | None) -> ExplanationSummary:
            return self._summary(dataset_label, feature, locality, class_selector)

        def classes_fn() -> list[str]:
            return self._classes(dataset_label)

        return SummarySource(summary_fn, classes_fn)

    def _summary(
        self, dataset_label: str, feature: str, locality: str, class_selector: str | int | None
    ) -> ExplanationSummary:
        """Return the (cached) summary of one locality and class."""
        selector = class_selector if class_selector is not None else self._class_selector
        key = (dataset_label, feature, locality, selector)
        if key not in self._summary_cache:
            explanation = self._explanation("", dataset_label, feature, locality)
            self._summary_cache[key] = ExplanationSummary(
                explanation,
                feature,
                selector,
                feature_kind=self._feature_kind(dataset_label, feature),
            )
        return self._summary_cache[key]

    def _render_distribution(
        self, coord: Coordinate, canvas: Canvas, box: FeatureDistributionBox
    ) -> None:
        """Render the distribution cell of one column."""
        column = feature_column(self._base_dataframe(coord.dataset), coord.feature).to_numpy()
        kind = self._feature_kind(coord.dataset, coord.feature)
        params: dict[str, Any] = {
            "pdf": self._distribution_pdf,
            "bins": self._distribution_bins(coord.dataset, coord.feature, kind),
            "top_space_factor": self._top_space_factor,
            "rug_size": self._rug_size,
        }
        if kind is FeatureKind.CATEGORICAL:
            # One bar per category, at the category positions of the cells above.
            params["categories"] = self._categories(coord.dataset, coord.feature)
        else:
            params.update(self._numerical_distribution_params(coord.dataset, coord.feature))
        box.render(list(column), canvas, self._backend, feature_kind=kind, params=params)

    def _numerical_distribution_params(self, dataset_label: str, feature: str) -> dict[str, Any]:
        """Return the K-line and KDE-line params of a numerical distribution cell."""
        params: dict[str, Any] = {}
        if self._distribution_reliability:
            x, values, units = self._reliability_curve(dataset_label, feature)
            params["reliability"] = (x, values)
            params["reliability_units"] = units
        if self._distribution_pdf:
            # Span the KDE line over the studied-feature grid (what the cells
            # above plot), not just where the samples fall.
            grid = np.asarray(
                self._feature_configuration(dataset_label, feature).feature_values, dtype=float
            )
            params["pdf_range"] = (float(grid.min()), float(grid.max()))
            params["pdf_kernel"] = self._pdf_kernel(dataset_label, feature)
        return params

    def _distribution_bins(self, dataset_label: str, feature: str, kind: FeatureKind) -> Any:
        """Return the histogram bins of a distribution cell."""
        if feature in self._feature_bins:
            return self._feature_bins[feature]
        if kind is not FeatureKind.NUMERICAL:
            return "auto"
        values = feature_column(self._base_dataframe(dataset_label), feature)
        column = values.to_numpy(dtype=float).reshape(-1, 1)
        try:
            return list(BinLimits.from_silverman_bins(column).limits[0])
        except (ValueError, ZeroDivisionError, OverflowError):
            return "auto"

    def _pdf_kernel(self, dataset_label: str, feature: str) -> DegeneratedKernel | None:
        """Return the 1-D kernel of the distribution-row KDE line for ``feature``.

        It is the marginal, on ``feature``'s dimension, of the ``"kernel"``
        locality the l-PDP cells use (localities are defined over the studied
        features, so the dimension is the feature's position among them).
        ``None`` (library default KDE) when that locality is not a kernel.
        """
        context = self._feature_context(dataset_label, feature)
        registry = context.locality_context.registry
        kernel = registry.get("kernel") if registry.contains("kernel") else None
        if not isinstance(kernel, DegeneratedKernel):
            return None
        index = context.configuration_context.features_to_study().index(feature)
        return kernel.marginal(index)

    def _reliability_curve(
        self, dataset_label: str, feature: str
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Return the normalization-factor line ``(x, values, units)``.

        In ``"count"`` units it is the absolute ``K_{x_S}`` (``K ~= N p(x_S)``
        with a kernel ``"kernel"`` locality, a one-dimensional density); in
        ``"relative"`` units ``K / max K``.
        """
        units = self._resolve_reliability_units(dataset_label, feature)
        summary = self._summary(dataset_label, feature, "kernel", None)
        x = np.asarray(summary.feature_values(), dtype=float)
        if units == "count":
            return x, summary.normalization_factor(), units
        return x, summary.reliability(), units

    def _resolve_reliability_units(self, dataset_label: str, feature: str) -> str:
        """Return the units (``"count"`` or ``"relative"``) of a feature's K line.

        ``"auto"`` is ``"count"`` when the feature's ``"kernel"`` locality is a
        kernel and ``"relative"`` otherwise.

        Raises:
            ValueError: If ``reliability_units`` is ``"count"`` and the
                ``"kernel"`` locality is not a kernel (``K`` is then no density).
        """
        registry = self._feature_context(dataset_label, feature).locality_context.registry
        locality = registry.get("kernel")
        is_kernel = isinstance(locality, DegeneratedKernel)
        if self._reliability_units == "auto":
            return "count" if is_kernel else "relative"
        if self._reliability_units == "count" and not is_kernel:
            raise ValueError(
                "reliability_units='count' needs the 'kernel' locality to be a kernel, "
                f"but feature {feature!r} uses a {type(locality).__name__}; "
                "use 'relative' or 'auto'"
            )
        return self._reliability_units

    # ------------------------------------------------------------------
    # Ticks, legends, titles and panel labels
    # ------------------------------------------------------------------

    def _apply_ticks(self, panel: PanelGrid, binding: GridBinding) -> None:
        """Set the x ticks of categorical features and of ``feature_ticks``.

        The techniques set their own ticks while the cells render, so these are
        set afterwards, on every cell of the feature (both backends).
        """
        cells: list[tuple[Canvas | None, Coordinate]] = [
            (panel.cell(row, col), binding.coordinate(row, col))
            for row in range(binding.rows())
            for col in range(binding.cols())
        ]
        cells += [
            (panel.distribution_cell(col), binding.coordinate(0, col))
            for col in range(binding.cols())
        ]
        for canvas, coord in cells:
            ticks = self._ticks(coord.dataset, coord.feature)
            if canvas is not None and ticks:
                set_x_ticks(canvas, ticks)

    def _apply_axis_style(self, panel: PanelGrid, binding: GridBinding) -> None:
        """Apply ``feature_limits`` and ``show_ticks`` on every cell of each column."""
        if not self._feature_limits and self._show_ticks:
            return
        for col in range(binding.cols()):
            limits = self._feature_limits.get(binding.coordinate(0, col).feature)
            column: list[Canvas | None] = [panel.cell(row, col) for row in range(binding.rows())]
            column.append(panel.distribution_cell(col))
            for canvas in column:
                if canvas is not None:
                    style_cell_axes(canvas, limits, show_ticks=self._show_ticks)

    def _ticks(self, dataset_label: str, feature: str) -> dict[float, str] | None:
        """Return the x ticks of a feature: ``feature_ticks``, else category names."""
        ticks = self._feature_ticks.get(feature)
        if ticks is not None:
            return ticks
        if self._feature_kind(dataset_label, feature) is not FeatureKind.CATEGORICAL:
            return None
        categories = self._categories(dataset_label, feature)
        return {float(index): category_label(value) for index, value in enumerate(categories)}

    def _finish_matplotlib(self, panel: PanelGrid, binding: GridBinding) -> None:
        """Apply the figure-level options on the matplotlib cells."""
        title_size = self._title_font_size if self._title_font_size is not None else "large"
        if self._distribution_shared_y:
            distribution = [panel.distribution_cell(col) for col in range(binding.cols())]
            share_distribution_y_matplotlib(distribution, self._top_space_factor)
        if self._legend_cell is not None:
            single_matplotlib_legend(_all_cells(panel, binding), panel.cell(*self._legend_cell))
        if self._legend_font_size is not None:
            for axes in matplotlib_axes(_all_cells(panel, binding)):
                resize_legend(axes, self._legend_font_size)
        if self._panel_labels is not None:
            panel_size = self._panel_label_font_size or title_size
            matplotlib_panel_labels(_first_column(panel, binding), self._panel_labels, panel_size)
        if self._column_titles is not None:
            top_row = [panel.cell(0, col) for col in range(binding.cols())]
            for axes, title in zip(matplotlib_axes(top_row), self._column_titles, strict=True):
                axes.set_title(title, fontsize=title_size)

    def _finish_plotly(self, panel: PanelGrid, binding: GridBinding) -> None:
        """Apply the figure-level options and merge the cells into the plotly figure."""
        title_size = self._title_font_size or _PLOTLY_TITLE_SIZE
        if self._distribution_shared_y:
            share_distribution_y_plotly(
                [panel.distribution_cell(col) for col in range(binding.cols())]
            )
        canvas = panel.canvas()
        assert isinstance(canvas, PlotlyCanvas)
        figure = canvas.fig()
        if self._legend_font_size is not None:
            figure.update_layout(legend_font_size=self._legend_font_size)
        if self._legend_cell is not None:
            place_plotly_legend(figure, self._legend_cell)
        if self._panel_labels is not None:
            panel_size = self._panel_label_font_size or title_size
            plotly_panel_labels(figure, self._panel_labels, panel_size)
        if self._column_titles is not None:
            plotly_column_titles(figure, self._column_titles, title_size)

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    def _build_binding(self) -> GridBinding:
        """Bind rows and columns; the third dimension must be single-valued."""
        fixed: dict[str, Any] = {}
        for kind in DIMENSION_KINDS:
            if kind in (self._rows_kind, self._cols_kind):
                continue
            values = self._entries(kind)
            if len(values) != 1:
                raise ValueError(
                    f"{kind!r} has multiple values but is not bound to rows or columns"
                )
            fixed[kind] = values[0]
        return GridBinding(
            self._dimension(self._rows_kind), self._dimension(self._cols_kind), fixed
        )

    def _dimension(self, kind: str) -> PlotDimension:
        """Return the plot dimension of a coordinate kind."""
        if kind == "technique":
            return TechniqueDimension(self._technique_names)
        if kind == "feature":
            return FeatureDimension(self._features)
        return DatasetDimension(self._dataset_labels)

    def _builder(self) -> MatplotlibFigureBuilder | PlotlyFigureBuilder:
        """Return the figure builder of the backend."""
        if self._backend == "matplotlib":
            return MatplotlibFigureBuilder()
        return PlotlyFigureBuilder()

    def _explanation(
        self, technique_name: str, dataset_label: str, feature: str, locality: str
    ) -> FGXplanation:
        """Return the (cached) explanation of one locality."""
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
        """Return the single-study-feature explanation context of ``feature``.

        The source context itself when it studies exactly ``feature`` (a copy
        sharing its predictions when ``localities`` overrides apply), otherwise
        a context derived from the base configuration with the feature's
        configuration; ``localities`` overrides are registered on it.
        """
        key = (dataset_label, feature)
        if key not in self._feature_context_cache:
            source = self._context(dataset_label)
            overrides = self._locality_overrides(feature)
            if studies_only(source, feature):
                context = copy_with_localities(source, overrides) if overrides else source
            else:
                base = source.configuration_context.base_configuration
                configuration = self._feature_configuration(dataset_label, feature)
                context = ExplanationContext(ConfigurationContext(base, [configuration]))
                replace_localities(context, overrides)
            self._feature_context_cache[key] = context
        return self._feature_context_cache[key]

    def _locality_overrides(self, feature: str) -> dict[str, Locality]:
        """Return the ``localities`` overrides of a feature (per-feature entries win)."""
        return {**self._shared_localities, **self._feature_localities.get(feature, {})}

    def _feature_configuration(self, dataset_label: str, feature: str) -> FeatureConfiguration:
        """Return the (cached) configuration a feature is explained with.

        The source context's configuration of the feature when it has one,
        otherwise the default built from the ``categorical_features``,
        ``categorical_smoothing``, ``cyclic_features``, ``grid_size``,
        ``kernel`` and ``bandwidth_factor`` options.
        """
        key = (dataset_label, feature)
        if key not in self._feature_configuration_cache:
            source = self._context(dataset_label)
            configuration = configured_feature(source, feature)
            if configuration is None:
                dataframe = self._base_dataframe(dataset_label)
                categorical = self._is_categorical(dataframe, feature)
                if categorical and feature in self._periods:
                    raise ValueError(
                        f"feature {feature!r} is categorical and cannot be in cyclic_features"
                    )
                configuration = build_feature_configuration(
                    dataframe,
                    feature,
                    categorical=categorical,
                    n_points=self._grid_size,
                    period=self._periods.get(feature),
                    smoothing=self._feature_smoothing.get(feature, self._smoothing),
                    kernel=self._kernel,
                    bandwidth_factor=self._bandwidth_factor,
                )
            self._feature_configuration_cache[key] = configuration
        return self._feature_configuration_cache[key]

    def _is_categorical(self, dataframe: DataFrame, feature: str) -> bool:
        """Return whether a feature the source does not configure is categorical."""
        if feature in self._categorical_features:
            return True
        return is_categorical_column(feature_column(dataframe, feature))

    def _feature_kind(self, dataset_label: str, feature: str) -> FeatureKind:
        """Return whether a feature is drawn as numerical or categorical."""
        if feature in self._categorical_features:
            return FeatureKind.CATEGORICAL
        if self._pregenerated is not None:
            return infer_feature_kind(self._pregenerated_values(feature))
        configuration = self._feature_configuration(dataset_label, feature)
        if isinstance(configuration, CategoricalFeatureConfiguration):
            return FeatureKind.CATEGORICAL
        return FeatureKind.NUMERICAL

    def _categories(self, dataset_label: str, feature: str) -> list[Any]:
        """Return the ordered categories (grid values) of a categorical feature."""
        if self._pregenerated is not None:
            return list(self._pregenerated_values(feature))
        return list(self._feature_configuration(dataset_label, feature).feature_values)

    def _pregenerated_values(self, feature: str) -> np.ndarray:
        """Return the grid values of a feature in the pre-generated explanations."""
        assert self._pregenerated is not None
        explanation = next(iter(self._pregenerated.values()))
        return np.asarray(explanation.predictions.grid()[feature])

    def _raw_data(self, dataset_label: str, feature: str) -> RawData:
        """Return the (cached) per-instance data of one ``(dataset, feature)``.

        Predictions come from the base configuration's cached
        :meth:`BaseConfiguration.get_real_predictions`, so the model runs on
        the reference dataset at most once per dataset.
        """
        key = (dataset_label, feature)
        if key not in self._raw_cache:
            column = feature_column(self._base_dataframe(dataset_label), feature).to_numpy()
            if self._feature_kind(dataset_label, feature) is FeatureKind.CATEGORICAL:
                raw_x = category_positions(column, self._categories(dataset_label, feature))
            else:
                raw_x = np.asarray(column, dtype=float)
            predictions = self._base(dataset_label).get_real_predictions()
            selected = class_key(list(predictions), self._class_selector)
            raw_y = np.asarray(predictions[selected], dtype=float)
            classes = self._classes(dataset_label)
            if not classes:
                self._raw_cache[key] = RawData(raw_x, raw_y)
            else:
                probabilities = {
                    name: np.asarray(predictions[name], dtype=float) for name in classes
                }
                matrix = np.column_stack([probabilities[name] for name in classes])
                predicted = np.asarray(classes)[np.argmax(matrix, axis=1)]
                self._raw_cache[key] = RawData(raw_x, raw_y, predicted, column, probabilities)
        return self._raw_cache[key]

    def _classes(self, dataset_label: str) -> list[str]:
        """Return the class names of a classification model (empty for regression)."""
        classes = self._base(dataset_label).classes()
        return list(classes) if len(classes) > 1 else []

    def _context(self, dataset_label: str) -> ExplanationContext:
        """Return the source context of a dataset."""
        context = self._datasets.get(dataset_label)
        if context is None:
            raise ValueError(
                "raw-data and distribution layers require an ExplanationContext source"
            )
        return context

    def _base(self, dataset_label: str) -> BaseConfiguration:
        """Return the base configuration (model and reference dataset) of a dataset."""
        return self._context(dataset_label).configuration_context.base_configuration

    def _base_dataframe(self, dataset_label: str) -> DataFrame:
        """Return the reference dataset of a dataset as a DataFrame."""
        return dataframe_of(self._base(dataset_label))


def _all_cells(panel: PanelGrid, binding: GridBinding) -> list[Canvas | None]:
    """Return every cell: the main cells in row-major order, then the distribution row."""
    cells: list[Canvas | None] = [
        panel.cell(row, col) for row in range(binding.rows()) for col in range(binding.cols())
    ]
    cells += [panel.distribution_cell(col) for col in range(binding.cols())]
    return cells


def _first_column(panel: PanelGrid, binding: GridBinding) -> list[Canvas | None]:
    """Return the first cell of every rendered row, the distribution row last."""
    cells: list[Canvas | None] = [panel.cell(row, 0) for row in range(binding.rows())]
    cells.append(panel.distribution_cell(0))
    return cells
