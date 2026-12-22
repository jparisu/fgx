"""The standard explanation figure: a grid of canvases crossing two dimensions."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from fgx.coring import ExplanationContext
from fgx.coring.configuring.basing import BaseConfiguration
from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.coring.configuring.localiting.LocalityConfiguration import KernelFactory
from fgx.explaining._shared import (
    BACKENDS,
    BAND_MODES,
    check_feature_names,
    dataset_columns,
    default_context,
    feature_kind,
    keys_as_names,
    normalize_features,
    resolve_categorical_smoothing,
    resolve_cyclic_features,
    resolve_index,
    resolve_localities,
    study_feature,
    validate_bandwidth_factor,
    validate_choice,
    validate_class_selector,
    validate_grid_size,
)
from fgx.explaining.canvasing import Canvas
from fgx.explaining.canvasing._shared import LayerEntry, resolve_layers
from fgx.explaining.gridding._shared import (
    DEFAULT_DATASET_LABEL,
    DIMENSION_KINDS,
    Binding,
    Coordinate,
    bind,
    normalize_contexts,
    panel_letter,
    resolve_axis_labels,
    resolve_column_titles,
    resolve_feature_limits,
    resolve_feature_ticks,
    resolve_legend_cell,
    resolve_panel_labels,
    technique_rows,
    validate_font_size,
)
from fgx.explaining.layering import DistributionLayer, Layer, LayerRegistry
from fgx.explaining.layering.DistributionLayer import RELIABILITY_UNITS
from fgx.explaining.summarizing import FeatureKind
from fgx.mathing.localiting import Locality
from fgx.mathing.localiting.kerneling import NormalizedGaussianKernel
from fgx.utilizing.structuring import GenericRegistry
from fgx.visualizing.composing import (
    GridShape,
    MatplotlibFigureBuilder,
    PanelGrid,
    PlotlyFigureBuilder,
)

_DEFAULT_TECHNIQUES: list[Any] = [["ICE", "PDP"], ["l-ICE", "l-PDP"], ["m-ICE", "m-PDP"]]
"""The default rows of techniques: PDP, l-PDP and m-PDP, each over its ICE curves."""
_CELL_WIDTH = 4.0
"""Default width (inches) of one column."""
_CELL_HEIGHT = 2.4
"""Default height (inches) of one main row."""
_DISTRIBUTION_HEIGHT = 0.35
"""Relative height of the distribution row (as the figure builders draw it)."""

ContextSource = (
    ExplanationContext
    | Sequence[ExplanationContext]
    | Mapping[str, ExplanationContext | Sequence[ExplanationContext]]
)
"""The contexts of a grid plot: one, a list (one dataset) or ``{label: contexts}``."""

FeatureEntry = str | int | FeatureConfiguration
"""A feature of :meth:`ExplanationGridPlot.from_default`: a name, a label or a configuration."""

TechniqueRows = LayerEntry | Sequence[LayerEntry | list[LayerEntry]]
"""The techniques of a grid: rows of technique entries (a plain entry is a row of one)."""


class ExplanationGridPlot:
    """The standard explanation figure: a grid of canvases that share their axes.

    Rows and columns each bind to a varying dimension (techniques, features or
    datasets); the remaining dimension must be single-valued. Every cell is a
    :class:`~fgx.explaining.canvasing.Canvas` the grid builds itself: the row
    of techniques of the cell drawn for its feature and dataset. Cells in a
    column share the x axis and cells in a row share the y axis (or every cell,
    with ``shared_y="all"``). An optional shorter distribution row draws the
    feature distribution under each column. Works on both backends.

    Every cell explains one study feature ``x_S`` (``|S| = 1``), so the plot
    takes one :class:`~fgx.coring.ExplanationContext` per feature and dataset,
    each studying exactly that feature. The context fixes everything about the
    explanation: the model and data, the grid of the feature (its
    ``CategoricalFeatureConfiguration`` draws it as categories) and the
    localities the techniques use (``"uniform"`` for PDP, ``"marginal"`` for
    m-PDP and ``"kernel"`` for l-PDP). The contexts keep their cached
    predictions, so a context explained before is not computed again.

    :meth:`from_default` builds the contexts from a base configuration and
    feature names, with the library defaults and a few options (cyclic and
    categorical features, the kernel and its bandwidth, custom localities).

    Where no instance supports a feature value (an empty m-PDP bin, a kernel
    weight of exactly zero) the explanation is NaN and every technique draws a
    gap there.
    """

    def __init__(
        self,
        contexts: ContextSource,
        techniques: TechniqueRows | None = None,
        *,
        rows: str = "technique",
        cols: str = "feature",
        distribution: bool = True,
        distribution_pdf: bool = False,
        distribution_reliability: bool = False,
        distribution_relative: bool = True,
        distribution_fade_outside: bool = True,
        distribution_shared_y: bool = True,
        top_space_factor: float = 0.05,
        rug_size: float = 20.0,
        feature_bins: dict[str, Any] | None = None,
        shared_y: bool | str = True,
        width: float | None = None,
        height: float | None = None,
        class_selector: str | int | None = None,
        band_mode: str = "std",
        registry: GenericRegistry[Layer] | None = None,
        axis_font_size: float | None = None,
        legend_font_size: float | None = None,
        axis_labels: Mapping[str, str] | None = None,
        feature_ticks: Mapping[str, Mapping[float, str]] | None = None,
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
            contexts: The explanation contexts, each studying exactly one
                feature: one context, a list of contexts (one dataset, one
                feature each; their order is the order of the features), or a
                mapping of dataset label to a context or a list of contexts
                (several datasets, which must explain the same features).
            techniques: The rows of techniques. A row is a list of techniques
                drawn in one cell, in order; a technique alone is a row of one.
                A technique is a layer registry name (``"PDP"``, ``"l-ICE"``,
                ``"raw"``, ...), a ``(name, params)`` pair whose params are names
                of the layer's ``default_params()``, or a
                :class:`~fgx.explaining.layering.Layer`. Defaults to
                ``[["ICE", "PDP"], ["l-ICE", "l-PDP"], ["m-ICE", "m-PDP"]]``.
            rows: Coordinate kind bound to rows (``technique`` / ``feature`` /
                ``dataset``).
            cols: Coordinate kind bound to columns.
            distribution: Whether to add a per-column distribution row.
            distribution_pdf: Overlay a KDE density curve on the distribution row.
                The curve uses the ``"kernel"`` locality of the cell's context
                when it is a kernel (the same kernel as l-PDP, a cyclic kernel
                included), and the library default KDE otherwise.
            distribution_reliability: Overlay the l-PDP normalization factor
                ``K_{x_S} = sum_i K(x_S, x_S^(i))`` (paper Eq. (7)) on the
                distribution row of a numerical feature, in the units chosen by
                ``reliability_units``.
            distribution_relative: Divide each distribution cell by its tallest
                bar or line, so it spans ``0`` to ``1`` (default). Bars of
                different features (densities per degree, per month...) then
                compare on one shared axis. ``False`` draws absolute counts or
                densities: use it when every column shows the same feature
                (e.g. ``cols="dataset"``) to compare their sizes.
            distribution_fade_outside: Draw the parts of the bars outside the
                feature values (before the first or after the last one, where
                no curve is computed) faded and with a dashed border (default).
                ``False`` draws every bar alike.
            distribution_shared_y: Give every distribution cell the same y range
                (scaled to the tallest bar across all columns), so every column
                reads on the axis of the first one (default). ``False`` scales
                each cell to its own bars.
            top_space_factor: Headroom above the tallest distribution bar; the
                tallest bar occupies ``1 - top_space_factor`` of the cell height
                (``0.05`` -> 95%).
            rug_size: Marker size (points^2) of the per-instance rug ticks in the
                distribution row.
            feature_bins: Optional per-feature histogram bin spec (int or edges)
                of numerical features; the others default to the marginal
                bins (one per integer of an integer feature, Silverman bins
                otherwise). It may name columns the grid does not study.
            shared_y: Share the y axis across cells of the same main row;
                ``"all"`` gives every main cell one y range, so the rows read
                on the same scale. The distribution row keeps its own.
            width: Optional overall figure width in inches.
            height: Optional overall figure height in inches.
            class_selector: Class to plot for classification (a class name or
                its position). By default the second class of a binary
                classifier (its positive class), the first class otherwise.
                The row label of a
                row that draws one class names it, e.g. ``"PDP: P(yes)"``,
                unless ``axis_labels`` gives that row's text.
            band_mode: Band mode (``"std"`` or ``"minmax"``) of the band layers,
                unless their own params set ``mode``.
            registry: Layer registry of the technique names; the built-in
                :data:`~fgx.explaining.layering.LayerRegistry` by default.
            axis_font_size: Font size (points) of the axis labels and tick
                numbers of every cell; the backend default when omitted.
            legend_font_size: Font size (points) of the legend text (e.g. the
                class legends of classification techniques); the technique or
                backend default when omitted.
            axis_labels: Optional text drawn on the axes in place of a row or
                column name (a feature or dataset name, or the label of a row
                of techniques: its names joined with ``" + "``), e.g.
                ``{"x1": "$x_1$", "l-PDP-std + l-PDP": "l-PDP ± std"}``. Matplotlib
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
                ``"relative"`` otherwise (e.g. a ``"kernel"`` locality with
                bins).
            feature_limits: Optional x range per study feature,
                ``{feature: (low, high)}``, applied to every cell of that
                feature's column (the distribution cell included).
            show_ticks: ``False`` removes the tick marks and numbers of every
                cell, for figures read by their shapes.

        Raises:
            TypeError: If ``contexts`` is not a context, a list of contexts or a
                mapping of them, or a text, tick, panel label, column title,
                legend cell, class selector or technique params has the wrong
                type.
            ValueError: If a font size is not positive, a text has an unclosed
                text-font command, ``band_mode`` / ``rows`` /
                ``cols`` / ``reliability_units`` is not supported, ``contexts``
                or ``techniques`` is empty, a context does not study exactly one
                feature, a dataset explains a feature twice, the datasets
                explain different features, a technique or technique param is
                unknown, a technique cannot draw a cell (see
                :meth:`~fgx.explaining.layering.Layer.check`: a missing
                locality, a class technique on a regression...),
                ``feature_bins`` names a column of no dataset or a categorical
                feature, or the panel labels, column titles or legend cell do
                not match the grid.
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
        self._backend = "matplotlib"
        self._band_mode = validate_choice("band_mode", band_mode, BAND_MODES)
        self._rows_kind = validate_choice("rows", rows, DIMENSION_KINDS)
        self._cols_kind = validate_choice("cols", cols, DIMENSION_KINDS)
        self._registry = registry if registry is not None else LayerRegistry
        self._class_selector = class_selector
        self._reliability_units = validate_choice(
            "reliability_units", reliability_units, RELIABILITY_UNITS
        )

        self._technique_rows = technique_rows(
            techniques if techniques is not None else _DEFAULT_TECHNIQUES
        )
        resolved_rows = [resolve_layers(row, self._registry) for row in self._technique_rows]
        self._technique_labels = [" + ".join(label for label, _ in row) for row in resolved_rows]
        self._contexts, self._features = normalize_contexts(contexts)
        self._dataset_labels = list(self._contexts.keys())
        self._distribution = distribution
        self._distribution_pdf = distribution_pdf
        self._distribution_reliability = distribution_reliability
        self._distribution_relative = distribution_relative
        self._distribution_fade_outside = distribution_fade_outside
        self._distribution_shared_y = distribution_shared_y
        self._top_space_factor = top_space_factor
        self._rug_size = rug_size
        self._feature_bins = keys_as_names(feature_bins or {})
        self._shared_y = shared_y
        self._width = width
        self._height = height
        self._axis_font_size = axis_font_size
        self._legend_font_size = legend_font_size
        self._title_font_size = title_font_size
        self._panel_labels = self._resolve_panel_labels(resolve_panel_labels(panel_labels))
        self._column_titles = self._resolve_column_titles(resolve_column_titles(column_titles))
        self._legend_cell = self._resolve_legend_cell(resolve_legend_cell(legend_cell))
        self._panel: PanelGrid | None = None
        self._check_cells([[layer for _, layer in row] for row in resolved_rows])

    @classmethod
    def from_default(
        cls,
        base: BaseConfiguration | Mapping[str, BaseConfiguration],
        features: FeatureEntry | Sequence[FeatureEntry],
        *,
        categorical_features: str | int | Sequence[str | int] | None = None,
        cyclic_features: Mapping[str, float] | None = None,
        categorical_smoothing: float | Mapping[str, float] | None = None,
        grid_size: int | None = None,
        kernel: KernelFactory = NormalizedGaussianKernel,
        bandwidth_factor: float = 1.0,
        localities: Mapping[str, Locality | Mapping[str, Locality]] | None = None,
        **options: Any,
    ) -> ExplanationGridPlot:
        """Build a grid plot with one default context per feature and dataset.

        For each dataset and feature it builds an
        :class:`~fgx.coring.ExplanationContext` that studies only that feature:

        - the feature configuration: the one given in ``features``, or the
          default one, the observed categories for a categorical feature
          (``categorical_features``, or a string / object / ``category`` /
          boolean column) and, for a numerical one, every integer of an
          integer feature with at most ``25`` values or ``grid_size`` evenly
          spaced values over the observed range;
        - the localities: the three defaults of
          :func:`~fgx.coring.configuring.localiting.default_localities`, with
          ``kernel``, ``bandwidth_factor``, the period of ``cyclic_features`` and
          the ``categorical_smoothing``, then the ``localities`` overrides.

        Args:
            base: The model and its reference dataset, or a mapping of dataset
                label to them (one column or row per dataset with
                ``cols="dataset"`` or ``rows="dataset"``).
            features: One or more study features: names, column labels (the
                ``0`` of ``DataFrame(array)`` is named ``"0"``), or
                :class:`~fgx.coring.configuring.featuring.FeatureConfiguration`
                objects to choose the exact grid.
            categorical_features: Features to treat as categorical even when
                numerically encoded: they study their observed categories
                (``CategoricalFeatureConfiguration``). String, object,
                ``category`` and boolean columns are categorical anyway. A
                categorical feature is drawn at x positions ``0 .. gamma - 1``
                with the category names as ticks, one histogram bar per category,
                no rug and no reliability line.
            cyclic_features: Period of each cyclic numerical feature, e.g.
                ``{"mnth": 12}``: its kernel distance wraps around the period
                (December and January are one month apart).
            categorical_smoothing: Aitchison-Aitken ``lambda`` of the categorical
                kernel (paper Eq. (10)) for every categorical feature (a number)
                or per feature (a mapping); ``0`` keeps only the same category,
                ``(gamma - 1) / gamma`` weighs every category alike (the PDP).
                The library default (``0.1``) when omitted. It weights the
                l-PDP / l-ICE of the feature and the ``l-PDP-class`` violins
                (which are weighted by default, as in the paper).
            grid_size: Number of evenly spaced grid values of a numerical
                feature given by name; ``None`` (default) uses every integer of
                an integer feature with at most ``25`` values, and ``100``
                values otherwise.
            kernel: Kernel of the l-PDP ``"kernel"`` locality of the numerical
                features: a kernel class such as
                :class:`~fgx.mathing.localiting.kerneling.EpanechnikovKernel`
                (a custom subclass included) or any callable that builds a
                one-dimensional kernel from its bandwidth. The paper's
                normalized Gaussian by default. Cyclic and categorical features
                keep their wrappers around it. Bounded kernels give no weight
                beyond the bandwidth, so the l-PDP has gaps where no instance is
                that close.
            bandwidth_factor: Positive factor applied to the Silverman width
                ``h`` of the l-PDP kernel (``H`` is multiplied by its square);
                ``1.0`` (default) keeps the paper's bandwidth, larger values
                smooth more.
            localities: Localities that replace the defaults or add new names
                (``"uniform"`` / ``"marginal"`` / ``"kernel"`` or new names).
                ``{name: Locality}`` applies to every feature and
                ``{feature: {name: Locality}}`` to one feature (both forms may be
                mixed; per-feature entries win). Every context explains one
                feature, so the localities must be one-dimensional. Use it to
                force a fixed binning/bandwidth across columns (e.g. one shared
                ``marginal`` so every column bins the studied feature
                identically) instead of each dataset's own Silverman fit.
            **options: Every other argument of the constructor (techniques,
                rows, columns, sizes, fonts, ...).

        Returns:
            The grid plot.

        Raises:
            TypeError: If ``base`` is not a base configuration or a mapping of
                them, or a feature, period, smoothing or locality has the wrong
                type.
            ValueError: If ``features`` or ``base`` is empty, a feature is not
                a column of a dataset, ``categorical_features``,
                ``cyclic_features``, ``categorical_smoothing`` or ``localities``
                names a column of no dataset, ``categorical_smoothing`` names a
                numerical feature, a feature is both cyclic and categorical,
                ``grid_size`` is below 2, ``bandwidth_factor``, a period or a
                smoothing is out of range, a locality is not one-dimensional, or
                the constructor rejects ``options``.
        """
        bases = _normalize_bases(base)
        entries = _feature_entries(features)
        names = [name for name, _ in entries]
        categorical = set(normalize_features(categorical_features, allow_empty=True))
        periods = resolve_cyclic_features(keys_as_names(cyclic_features))
        smoothing, feature_smoothing = resolve_categorical_smoothing(
            keys_as_names(categorical_smoothing)
        )
        shared_localities, feature_localities = resolve_localities(keys_as_names(localities))
        grid_size = validate_grid_size(grid_size)
        bandwidth_factor = validate_bandwidth_factor(bandwidth_factor)
        columns = dataset_columns(bases.values())
        check_feature_names("categorical_features", categorical, columns)
        check_feature_names("cyclic_features", periods, columns)
        check_feature_names("categorical_smoothing", feature_smoothing, columns)
        check_feature_names("localities", feature_localities, columns)
        both = sorted(set(periods) & categorical)
        if both:
            raise ValueError(f"feature(s) {both} cannot be both cyclic and categorical")

        contexts: dict[str, list[ExplanationContext]] = {}
        for label, dataset_base in bases.items():
            available = dataset_base.features()
            missing = [name for name in names if name not in available]
            if missing:
                raise ValueError(
                    f"feature(s) {missing} not in dataset {label!r}; features: {available}"
                )
            contexts[label] = [
                default_context(
                    dataset_base,
                    name,
                    given,
                    categorical=True if name in categorical else None,
                    period=periods.get(name),
                    smoothing=feature_smoothing.get(name, smoothing),
                    grid_size=grid_size,
                    kernel=kernel,
                    bandwidth_factor=bandwidth_factor,
                    localities={**shared_localities, **feature_localities.get(name, {})},
                )
                for name, given in entries
            ]
        _check_smoothing_features(feature_smoothing, contexts)
        if list(contexts) == [DEFAULT_DATASET_LABEL] and not isinstance(base, Mapping):
            return cls(contexts[DEFAULT_DATASET_LABEL], **options)
        return cls(contexts, **options)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self, backend: str | None = None) -> ExplanationGridPlot:
        """Build the figure and draw every cell.

        The grid keeps the figure, so :meth:`figure`, :meth:`save`,
        :meth:`to_bytes` and :meth:`show` reuse it while they ask for the same
        backend; a figure drawn before on the matplotlib backend is closed. On
        the plotly backend the cells are merged into the final figure here, so
        later changes to the cell panels of :meth:`panel` do not reach it;
        change :meth:`figure` instead.

        Args:
            backend: ``"matplotlib"`` or ``"plotly"``; ``None`` keeps the
                backend of the figure drawn before (matplotlib at first).

        Returns:
            ``self``.

        Raises:
            ValueError: If more than the two bound dimensions vary, the class
                selector names no class of a model, a feature cannot get its
                configuration (e.g. a categorical feature in ``cyclic_features``,
                or a smoothing above ``(gamma - 1) / gamma``), or
                ``reliability_units="count"`` draws the line of a numerical
                feature whose ``"kernel"`` locality is not a kernel, or
                ``backend`` is not supported.
            ImportError: If the plotly backend is selected without plotly.
        """
        if backend is not None:
            backend = validate_choice("backend", backend, BACKENDS)
        if self._panel is not None:
            self.close()
        self._backend = backend or self._backend
        binding = self._binding()
        self._validate_class_selector()
        grid = self._builder().build(self._grid_shape(binding))
        for row in range(binding.rows()):
            for col in range(binding.cols()):
                self._canvas(binding.coordinate(row, col)).draw(grid.cell(row, col))
        if self._distribution:
            for col in range(binding.cols()):
                cell = grid.distribution_cell(col)
                if cell is not None:
                    self._distribution_canvas(binding.coordinate(0, col)).draw(cell)
        self._apply_feature_ticks(grid, binding)
        self._apply_axis_style(grid, binding)
        self._decorate(grid)
        self._panel = grid
        return self

    def panel(self, backend: str | None = None) -> PanelGrid:
        """Return the built grid of panels, rendering first if needed.

        Args:
            backend: ``"matplotlib"`` or ``"plotly"``; ``None`` keeps the
                backend of the figure drawn before (matplotlib at first). A
                figure of another backend is drawn again.

        Returns:
            The grid of cell panels.

        Raises:
            ValueError: If ``backend`` is not supported.
        """
        if backend is not None:
            backend = validate_choice("backend", backend, BACKENDS)
        if self._panel is None or (backend is not None and backend != self._backend):
            self.render(backend)
        assert self._panel is not None
        return self._panel

    def canvas(self, row: int, col: int) -> Canvas:
        """Return the canvas the grid draws in a main cell.

        Args:
            row: Zero-based main row (negative values count from the end).
            col: Zero-based column (negative values count from the end).

        Returns:
            The canvas of that cell: its context gives the explanations, its
            layers what is drawn.

        Raises:
            ValueError: If the cell is out of range, or more than the two
                bound dimensions vary.
        """
        binding = self._binding()
        coordinate = binding.coordinate(
            resolve_index(row, binding.rows(), "row"), resolve_index(col, binding.cols(), "col")
        )
        return self._canvas(coordinate)

    def figure(self, backend: str | None = None) -> Any:
        """Return the backend figure, rendering first if needed.

        Args:
            backend: ``"matplotlib"`` or ``"plotly"``; ``None`` keeps the
                backend of the figure drawn before (matplotlib at first).

        Returns:
            The ``matplotlib.figure.Figure`` or the ``plotly.graph_objects.Figure``.

        Raises:
            ValueError: If ``backend`` is not supported.
            ImportError: If the plotly backend is chosen without plotly.
        """
        return self.panel(backend).figure_panel().backend_figure()

    def save(
        self, path: str | os.PathLike[str], *, backend: str | None = None, **kwargs: Any
    ) -> None:
        """Render (if needed) and write the figure to a file.

        Args:
            path: Destination file path; its suffix selects the format (e.g.
                ``.png``, ``.svg``, ``.pdf``; ``.html`` / ``.json`` on plotly).
            backend: ``"matplotlib"`` or ``"plotly"``; ``None`` keeps the
                backend of the figure drawn before (matplotlib at first).
            **kwargs: Backend export options (e.g. ``dpi=300`` on matplotlib,
                ``scale=2`` for a plotly image).

        Raises:
            ValueError: If ``backend`` is not supported or cannot write the
                format of ``path``.
            ImportError: If the plotly backend is chosen without plotly, or a
                plotly image format without kaleido.
        """
        self.panel(backend).save(path, **kwargs)

    def to_bytes(self, format: str = "png", *, backend: str | None = None, **kwargs: Any) -> bytes:
        """Render (if needed) and encode the figure in memory.

        Args:
            format: ``"png"`` (default), ``"svg"``, ``"pdf"``, ``"jpg"``, ... on
                matplotlib; ``"html"``, ``"json"`` or an image format (which
                needs kaleido) on plotly. Case-insensitive.
            backend: ``"matplotlib"`` or ``"plotly"``; ``None`` keeps the
                backend of the figure drawn before (matplotlib at first).
            **kwargs: Backend export options (e.g. ``dpi`` on matplotlib,
                ``include_plotlyjs="cdn"`` on plotly).

        Returns:
            The encoded figure.

        Raises:
            ValueError: If ``backend`` is not supported or cannot write
                ``format``.
            ImportError: If a plotly image format is requested without kaleido.
        """
        return self.panel(backend).to_bytes(format, **kwargs)

    def show(self, backend: str | None = None) -> None:
        """Render (if needed) and display the figure.

        Args:
            backend: ``"matplotlib"`` or ``"plotly"``; ``None`` keeps the
                backend of the figure drawn before (matplotlib at first).
        """
        self.panel(backend).show()

    def close(self) -> None:
        """Close the matplotlib figure, freeing its memory.

        Call it after :meth:`save` when drawing many figures in a loop. Later
        calls that need the figure draw it again. Nothing happens on the plotly
        backend or before the figure is drawn.
        """
        if self._panel is not None and self._panel.figure_panel().close():
            self._panel = None

    # ------------------------------------------------------------------
    # Option validation
    # ------------------------------------------------------------------

    def _entries(self, kind: str) -> list[Any]:
        """Return the values of a coordinate kind (technique rows, features or datasets)."""
        entries: dict[str, list[Any]] = {
            "technique": list(range(len(self._technique_rows))),
            "feature": list(self._features),
            "dataset": list(self._dataset_labels),
        }
        return entries[kind]

    def _labels(self, kind: str) -> list[str]:
        """Return the display labels of a coordinate kind."""
        if kind == "technique":
            return list(self._technique_labels)
        return [str(value) for value in self._entries(kind)]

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

    def _validate_class_selector(self) -> None:
        """Raise when the class selector names no class of a dataset's model."""
        if self._class_selector is None:
            return
        for label in self._dataset_labels:
            for feature in self._features:
                classes = self._context(label, feature).configuration.base_configuration.classes()
                validate_class_selector(self._class_selector, classes)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _binding(self) -> Binding:
        """Bind rows and columns; the third dimension must be single-valued."""
        return bind(
            self._rows_kind,
            self._cols_kind,
            {kind: self._entries(kind) for kind in DIMENSION_KINDS},
            {kind: self._labels(kind) for kind in DIMENSION_KINDS},
        )

    def _canvas(self, coordinate: Coordinate) -> Canvas:
        """Return the canvas of a main cell: its row of techniques for its feature."""
        return Canvas(
            self._context(coordinate.dataset, coordinate.feature),
            self._technique_rows[coordinate.technique],
            class_selector=self._class_selector,
            registry=self._registry,
            band_mode=self._band_mode,
        )

    def _distribution_canvas(self, coordinate: Coordinate) -> Canvas:
        """Return the canvas of the distribution cell of a column."""
        return Canvas(
            self._context(coordinate.dataset, coordinate.feature),
            self._distribution_layer(coordinate.feature),
            class_selector=self._class_selector,
        )

    def _distribution_layer(self, feature: str) -> DistributionLayer:
        """Return the layer of the distribution cell of ``feature``."""
        return DistributionLayer(
            params={
                "pdf": self._distribution_pdf,
                "bins": self._feature_bins.get(feature),
                "top_space_factor": self._top_space_factor,
                "rug_size": self._rug_size,
                "reliability": self._distribution_reliability,
                "relative": self._distribution_relative,
                "fade_outside": self._distribution_fade_outside,
                "reliability_units": self._reliability_units,
            }
        )

    def _check_cells(self, rows: list[list[Layer]]) -> None:
        """Check that every layer can draw the context of every cell.

        It runs :meth:`Layer.check` on every context with every row of layers
        and the distribution layer, and checks ``feature_bins``, so a mismatch
        shows when the grid is built. The model is not called.

        Raises:
            ValueError: If a layer cannot draw a context, or ``feature_bins``
                names a column of no dataset or a categorical feature.
        """
        columns = dataset_columns(
            context.configuration.base_configuration
            for contexts in self._contexts.values()
            for context in contexts.values()
        )
        check_feature_names("feature_bins", self._feature_bins, columns)
        for label in self._dataset_labels:
            for feature in self._features:
                context = self._context(label, feature)
                for layers in rows:
                    for layer in layers:
                        layer.check(context)
                if self._distribution:
                    self._distribution_layer(feature).check(context)
                if (
                    feature in self._feature_bins
                    and feature_kind(context) is FeatureKind.CATEGORICAL
                ):
                    raise ValueError(
                        "feature_bins applies to numerical features, "
                        f"but {feature!r} is categorical"
                    )

    def _grid_shape(self, binding: Binding) -> GridShape:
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

    def _row_label(self, binding: Binding, row: int) -> str:
        """Return the label of a main row.

        The ``axis_labels`` text when given; otherwise the row name, followed
        by ``: P(<class>)`` when every cell of the row draws that one class of
        a classifier (e.g. ``"PDP: P(yes)"``).
        """
        label = binding.row_labels()[row]
        if label in self._axis_labels:
            return self._axis_labels[label]
        drawn = {
            self._canvas(binding.coordinate(row, col)).drawn_class()
            for col in range(binding.cols())
        }
        if len(drawn) != 1 or None in drawn:
            return label
        name = str(drawn.pop())
        if self._backend == "matplotlib":
            name = name.replace("$", r"\$")  # a '$' would start matplotlib mathtext
        return f"{label}: P({name})"

    def _figsize(self, binding: Binding) -> tuple[float, float]:
        """Return the figure size in inches: ``4 x 2.4`` per main cell unless given."""
        if self._width is None and self._height is None:
            rows = binding.rows() + (_DISTRIBUTION_HEIGHT if self._distribution else 0.0)
            return binding.cols() * _CELL_WIDTH, rows * _CELL_HEIGHT
        rows_total = binding.rows() + (1 if self._distribution else 0)
        return (
            self._width if self._width is not None else binding.cols() * _CELL_WIDTH,
            self._height if self._height is not None else rows_total * _CELL_HEIGHT,
        )

    def _apply_feature_ticks(self, grid: PanelGrid, binding: Binding) -> None:
        """Set the ``feature_ticks`` of every cell of a feature (they replace the canvas ticks)."""
        if not self._feature_ticks:
            return
        for row in range(binding.rows()):
            for col in range(binding.cols()):
                ticks = self._feature_ticks.get(binding.coordinate(row, col).feature)
                if ticks:
                    grid.cell(row, col).set_x_ticks(ticks)
        for col in range(binding.cols()):
            ticks = self._feature_ticks.get(binding.coordinate(0, col).feature)
            cell = grid.distribution_cell(col)
            if cell is not None and ticks:
                cell.set_x_ticks(ticks)

    def _apply_axis_style(self, grid: PanelGrid, binding: Binding) -> None:
        """Apply ``feature_limits`` and ``show_ticks`` on every cell of each column."""
        if not self._feature_limits and self._show_ticks:
            return
        for col in range(binding.cols()):
            limits = self._feature_limits.get(binding.coordinate(0, col).feature)
            column = [grid.cell(row, col) for row in range(binding.rows())]
            distribution = grid.distribution_cell(col)
            if distribution is not None:
                column.append(distribution)
            for cell in column:
                if limits is not None:
                    cell.set_x_limits(*limits)
                if not self._show_ticks:
                    cell.hide_ticks()

    def _decorate(self, grid: PanelGrid) -> None:
        """Apply the figure-wide options: shared distribution y, legend, labels and titles."""
        if self._distribution_shared_y:
            grid.share_distribution_y(self._top_space_factor)
        if self._legend_cell is not None:
            grid.gather_legend(*self._legend_cell)
        if self._legend_font_size is not None:
            grid.resize_legends(self._legend_font_size)
        if self._panel_labels is not None:
            size = self._panel_label_font_size or self._title_font_size
            grid.set_panel_labels(self._panel_labels, size)
        if self._column_titles is not None:
            grid.set_column_titles(self._column_titles, self._title_font_size)

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    def _builder(self) -> MatplotlibFigureBuilder | PlotlyFigureBuilder:
        """Return the figure builder of the backend."""
        if self._backend == "matplotlib":
            return MatplotlibFigureBuilder()
        return PlotlyFigureBuilder()

    def _context(self, dataset_label: str, feature: str) -> ExplanationContext:
        """Return the context that explains ``feature`` in a dataset."""
        return self._contexts[dataset_label][feature]


def _check_smoothing_features(
    feature_smoothing: Mapping[str, float], contexts: Mapping[str, list[ExplanationContext]]
) -> None:
    """Raise an error when ``categorical_smoothing`` names a studied numerical feature."""
    numerical = sorted(
        {
            study_feature(context)
            for dataset_contexts in contexts.values()
            for context in dataset_contexts
            if study_feature(context) in feature_smoothing
            and feature_kind(context) is FeatureKind.NUMERICAL
        }
    )
    if numerical:
        raise ValueError(
            f"categorical_smoothing names the numerical feature(s) {numerical}; it applies "
            "to categorical features (see categorical_features)"
        )


def _normalize_bases(
    base: BaseConfiguration | Mapping[str, BaseConfiguration],
) -> dict[str, BaseConfiguration]:
    """Return the base configurations by dataset label."""
    if isinstance(base, BaseConfiguration):
        return {DEFAULT_DATASET_LABEL: base}
    if not isinstance(base, Mapping):
        raise TypeError("base must be a BaseConfiguration or a mapping of them")
    if not base:
        raise ValueError("base mapping must not be empty")
    for label, value in base.items():
        if not isinstance(value, BaseConfiguration):
            raise TypeError(f"base[{label!r}] must be a BaseConfiguration")
    return {str(label): value for label, value in base.items()}


def _feature_entries(
    features: FeatureEntry | Sequence[FeatureEntry],
) -> list[tuple[str, FeatureConfiguration | None]]:
    """Return ``(name, configuration or None)`` for every feature entry."""
    items: list[Any]
    if isinstance(features, (str, FeatureConfiguration)) or not isinstance(features, Sequence):
        items = [features]
    else:
        items = list(features)
    if not items:
        raise ValueError("features is empty; give at least one feature")
    entries: list[tuple[str, FeatureConfiguration | None]] = []
    for item in items:
        if isinstance(item, FeatureConfiguration):
            entries.append((item.study_feature, item))
        else:
            entries.append((str(item), None))
    names = [name for name, _ in entries]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"features repeats {repeated}")
    return entries
