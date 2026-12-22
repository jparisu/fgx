"""One explanation figure: the layers of one or more techniques for one feature."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from matplotlib.axes import Axes

from fgx.coring import ExplanationContext
from fgx.coring.configuring.basing import BaseConfiguration
from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.coring.configuring.localiting.LocalityConfiguration import KernelFactory
from fgx.explaining._shared import (
    BACKENDS,
    BAND_MODES,
    category_ticks,
    check_feature_names,
    class_key,
    class_names,
    default_context,
    feature_kind,
    keys_as_names,
    normalize_features,
    resolve_categorical_smoothing,
    resolve_cyclic_features,
    resolve_localities,
    study_feature,
    validate_bandwidth_factor,
    validate_choice,
    validate_class_selector,
    validate_grid_size,
)
from fgx.explaining.canvasing._shared import LayerEntry, resolve_layers
from fgx.explaining.layering import BandLayer, Layer, LayerRegistry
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
from fgx.visualizing.elementing.paneling import MatplotlibPanel, Panel, PlotlyPanel

_WIDTH = 6.0
"""Default width (inches) of a figure of one canvas."""
_HEIGHT = 4.0
"""Default height (inches) of a figure of one canvas."""


class Canvas:
    """One explanation figure: the layers of one or more techniques for one feature.

    A canvas takes an :class:`~fgx.coring.ExplanationContext` that studies one
    feature and the techniques to draw. A technique is a name of the layer
    registry (``"l-PDP"``, ``"l-ICE"``, ``"raw"``, ...), a ``(name, params)``
    pair whose params change its look, or a
    :class:`~fgx.explaining.layering.Layer` of your own; the layers are drawn
    in order, so ``["l-ICE", "l-PDP"]`` draws the l-ICE curves under the l-PDP
    mean.

    The canvas draws on a new figure (:meth:`figure`, :meth:`save`,
    :meth:`to_bytes`, :meth:`show`) or on a figure of your own (:meth:`draw`
    with matplotlib axes, or a plotly figure and its cell). Its context gives
    the explanations themselves: ``canvas.context().generate("kernel")`` is the
    :class:`~fgx.coring.FGXplanation` of the l-PDP.
    """

    def __init__(
        self,
        context: ExplanationContext,
        techniques: LayerEntry | Sequence[LayerEntry],
        *,
        class_selector: str | int | None = None,
        registry: GenericRegistry[Layer] | None = None,
        band_mode: str | None = None,
    ) -> None:
        """Store the context and resolve the techniques into layers.

        Args:
            context: The explanation context; it studies exactly one feature.
            techniques: One technique, or a list of techniques drawn in order.
            class_selector: Class drawn by the layers that draw one class of a
                classifier (a class name or its position). By default the
                second class of a binary classifier (its positive class), the
                first class otherwise.
            registry: Layer registry of the technique names; the built-in
                :data:`~fgx.explaining.layering.LayerRegistry` by default.
            band_mode: Band mode (``"std"`` or ``"minmax"``) of the band layers
                whose params do not set one.

        Raises:
            TypeError: If ``context`` is not an ``ExplanationContext``, a
                technique has the wrong type, or ``class_selector`` is neither a
                class name nor a position.
            ValueError: If the context does not study exactly one feature, there
                is no technique, a technique or one of its params is unknown,
                a layer cannot draw the context (see
                :meth:`~fgx.explaining.layering.Layer.check`: a missing
                locality, a class technique on a regression...),
                ``band_mode`` is not supported, or ``class_selector`` names no
                class of the model.
        """
        self._feature = study_feature(context)
        self._context = context
        self._registry = registry if registry is not None else LayerRegistry
        resolved = resolve_layers(techniques, self._registry)
        if band_mode is not None:
            validate_choice("band_mode", band_mode, BAND_MODES)
            resolved = [(label, _with_band_mode(layer, band_mode)) for label, layer in resolved]
        if class_selector is not None:
            validate_class_selector(
                class_selector, context.configuration.base_configuration.classes()
            )
        self._labels = [label for label, _ in resolved]
        self._layers = [layer for _, layer in resolved]
        for layer in self._layers:
            layer.check(context)
        self._class_selector = class_selector

    @classmethod
    def from_default(
        cls,
        base: BaseConfiguration,
        feature: str | int | FeatureConfiguration,
        techniques: LayerEntry | Sequence[LayerEntry],
        *,
        categorical_features: str | int | Sequence[str | int] | None = None,
        cyclic_features: Mapping[str, float] | None = None,
        categorical_smoothing: float | Mapping[str, float] | None = None,
        grid_size: int | None = None,
        kernel: KernelFactory = NormalizedGaussianKernel,
        bandwidth_factor: float = 1.0,
        localities: Mapping[str, Locality | Mapping[str, Locality]] | None = None,
        **options: Any,
    ) -> Canvas:
        """Build a canvas with the default context of one feature.

        The context studies ``feature``: with the given configuration, or with
        the observed categories of a categorical feature (in
        ``categorical_features``, or a string / object / ``category`` / boolean
        column) and the default grid of a numerical one: every integer of an
        integer feature with at most ``25`` values, ``grid_size`` evenly
        spaced values over the observed range otherwise. Its localities are the three defaults of
        :func:`~fgx.coring.configuring.localiting.default_localities`, then
        ``localities``.

        The options have the names and types of
        :meth:`ExplanationGridPlot.from_default
        <fgx.explaining.gridding.ExplanationGridPlot.from_default>`, so one
        dictionary of options serves both. A per-feature option may name
        columns the canvas does not study.

        Args:
            base: The model and its reference dataset.
            feature: The feature: its name, its column label (the ``0`` of
                ``DataFrame(array)`` is named ``"0"``), or a
                ``FeatureConfiguration`` to choose the grid.
            techniques: One technique, or a list of techniques drawn in order.
            categorical_features: Features to treat as categorical even when
                numerically encoded: they study their observed categories.
            cyclic_features: Period of each cyclic numerical feature, e.g.
                ``{"mnth": 12}``: its kernel distance wraps around the period.
            categorical_smoothing: Aitchison-Aitken ``lambda`` (paper
                Eq. (10)) of every categorical feature (a number) or per
                feature (a mapping); the library default when omitted.
            grid_size: Number of evenly spaced grid values of a numerical
                feature given by name; ``None`` (default) uses every integer of
                an integer feature with at most ``25`` values, and ``100``
                values otherwise.
            kernel: Kernel of the ``"kernel"`` locality of a numerical feature;
                the paper's normalized Gaussian by default.
            bandwidth_factor: Positive factor applied to the Silverman width of
                that kernel.
            localities: One-dimensional localities that replace the defaults or
                add new names: ``{name: Locality}``, or
                ``{feature: {name: Locality}}`` for one feature (per-feature
                entries win).
            **options: Every other argument of the constructor
                (``class_selector``, ``registry``, ``band_mode``).

        Returns:
            The canvas.

        Raises:
            TypeError: If ``base`` is not a base configuration, or an option has
                the wrong type.
            ValueError: If the feature or a per-feature option names a column
                that is not in the dataset, the feature is both cyclic and
                categorical, ``categorical_smoothing`` names it while it is
                numerical, an option is out of range, or the constructor
                rejects ``options``.
        """
        if not isinstance(base, BaseConfiguration):
            raise TypeError(f"base must be a BaseConfiguration, got {type(base).__name__}")
        configuration = feature if isinstance(feature, FeatureConfiguration) else None
        name = configuration.study_feature if configuration is not None else str(feature)
        categorical = set(normalize_features(categorical_features, allow_empty=True))
        periods = resolve_cyclic_features(keys_as_names(cyclic_features))
        smoothing, feature_smoothing = resolve_categorical_smoothing(
            keys_as_names(categorical_smoothing)
        )
        shared, per_feature = resolve_localities(keys_as_names(localities))
        columns = base.features()
        check_feature_names("categorical_features", categorical, columns)
        check_feature_names("cyclic_features", periods, columns)
        check_feature_names("categorical_smoothing", feature_smoothing, columns)
        check_feature_names("localities", per_feature, columns)
        if name in periods and name in categorical:
            raise ValueError(f"feature(s) {[name]} cannot be both cyclic and categorical")
        context = default_context(
            base,
            name,
            configuration,
            categorical=True if name in categorical else None,
            period=periods.get(name),
            smoothing=feature_smoothing.get(name, smoothing),
            grid_size=validate_grid_size(grid_size),
            kernel=kernel,
            bandwidth_factor=validate_bandwidth_factor(bandwidth_factor),
            localities={**shared, **per_feature.get(name, {})},
        )
        if name in feature_smoothing and feature_kind(context) is FeatureKind.NUMERICAL:
            raise ValueError(
                f"categorical_smoothing names the numerical feature(s) {[name]}; it applies "
                "to categorical features (see categorical_features)"
            )
        return cls(context, techniques, **options)

    def context(self) -> ExplanationContext:
        """Return the explanation context; its ``generate(locality)`` gives an explanation.

        Returns:
            The context given at construction.
        """
        return self._context

    def feature(self) -> str:
        """Return the name of the feature the canvas explains.

        Returns:
            The study feature of the context.
        """
        return self._feature

    def layers(self) -> list[Layer]:
        """Return the layers drawn, in order.

        Returns:
            A new list of the layers.
        """
        return list(self._layers)

    def label(self) -> str:
        """Return the names of the techniques joined with ``" + "``, e.g. ``"l-ICE + l-PDP"``.

        Returns:
            The label of the canvas.
        """
        return " + ".join(self._labels)

    def draws_one_class(self) -> bool:
        """Return whether a layer of the canvas draws one class of a classifier.

        Returns:
            ``True`` when any layer draws one class.
        """
        return any(layer.draws_one_class() for layer in self._layers)

    def drawn_class(self) -> str | None:
        """Return the class the canvas draws, when a layer draws one class of a classifier.

        Returns:
            The class name, or ``None`` for a regression model or when every
            layer draws every class.
        """
        classes = class_names(self._context)
        if not classes or not self.draws_one_class():
            return None
        return class_key(classes, self._class_selector)

    def draw(self, target: Any, row: int | None = None, col: int | None = None) -> None:
        """Draw every layer on a figure of your own; the target decides the backend.

        Args:
            target: A :class:`~fgx.visualizing.elementing.Panel`, a matplotlib
                ``Axes``, or a plotly ``Figure``.
            row: One-based row of the plotly cell to draw in, for a figure made
                with ``make_subplots``.
            col: One-based column of that cell.

        Raises:
            TypeError: If ``target`` is none of the supported targets.
            ValueError: If only one of ``row`` and ``col`` is given, or they are
                given for a target that is not a plotly figure.
        """
        if (row is None) != (col is None):
            raise ValueError("give both row and col, or neither")
        if isinstance(target, Panel):
            self._check_no_cell(row, target)
            self._draw_on(target)
            return
        if isinstance(target, Axes):
            self._check_no_cell(row, target)
            self._draw_on(MatplotlibPanel(target))
            return
        if not _is_plotly_figure(target):
            raise TypeError(
                "target must be a Panel, matplotlib Axes or a plotly Figure, "
                f"got {type(target).__name__}"
            )
        if row is None or col is None:
            self._draw_on(PlotlyPanel(target))
            return
        staging = type(target)()
        self._draw_on(PlotlyPanel(staging))
        PlotlyFigureBuilder.merge_cell(target, staging, row, col)

    def figure(
        self,
        *,
        backend: str = "matplotlib",
        width: float | None = None,
        height: float | None = None,
    ) -> Any:
        """Draw the canvas on a new figure and return it.

        The x axis is labelled with the feature and the y axis with
        :meth:`label` (followed by the class drawn, for a classifier).

        Args:
            backend: ``"matplotlib"`` or ``"plotly"``.
            width: Figure width in inches (``6`` by default; 100 pixels per
                inch on plotly).
            height: Figure height in inches (``4`` by default).

        Returns:
            The ``matplotlib.figure.Figure`` or the
            ``plotly.graph_objects.Figure``.

        Raises:
            ValueError: If ``backend`` is not supported.
            ImportError: If the plotly backend is chosen without plotly.
        """
        return self._build(backend, width, height).figure_panel().backend_figure()

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        backend: str = "matplotlib",
        width: float | None = None,
        height: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Draw the canvas on a new figure and write it to a file.

        Args:
            path: Destination file path; its suffix selects the format (e.g.
                ``.png``, ``.svg``, ``.pdf``; ``.html`` / ``.json`` on plotly).
            backend: ``"matplotlib"`` or ``"plotly"``.
            width: Figure width in inches.
            height: Figure height in inches.
            **kwargs: Backend export options (e.g. ``dpi=300`` on matplotlib,
                ``scale=2`` for a plotly image).

        Raises:
            ValueError: If ``backend`` is not supported or cannot write the
                format of ``path``.
        """
        grid = self._build(backend, width, height)
        grid.save(path, **kwargs)
        grid.figure_panel().close()

    def to_bytes(
        self,
        format: str = "png",
        *,
        backend: str = "matplotlib",
        width: float | None = None,
        height: float | None = None,
        **kwargs: Any,
    ) -> bytes:
        """Draw the canvas on a new figure and encode it in memory.

        Args:
            format: ``"png"`` (default), ``"svg"``, ``"pdf"``, ... on
                matplotlib; ``"html"``, ``"json"`` or an image format (which
                needs kaleido) on plotly.
            backend: ``"matplotlib"`` or ``"plotly"``.
            width: Figure width in inches.
            height: Figure height in inches.
            **kwargs: Backend export options (e.g. ``dpi`` on matplotlib).

        Returns:
            The encoded figure.

        Raises:
            ValueError: If ``backend`` is not supported or cannot write
                ``format``.
        """
        grid = self._build(backend, width, height)
        data = grid.to_bytes(format, **kwargs)
        grid.figure_panel().close()
        return data

    def show(
        self,
        *,
        backend: str = "matplotlib",
        width: float | None = None,
        height: float | None = None,
    ) -> None:
        """Draw the canvas on a new figure and display it.

        Args:
            backend: ``"matplotlib"`` or ``"plotly"``.
            width: Figure width in inches.
            height: Figure height in inches.

        Raises:
            ValueError: If ``backend`` is not supported.
        """
        self._build(backend, width, height).show()

    def _draw_on(self, panel: Panel) -> None:
        """Draw every layer on ``panel``, then the category names of a categorical feature."""
        for layer in self._layers:
            layer.draw(self._context, panel, self._class_selector)
        ticks = category_ticks(self._context)
        if ticks:
            panel.set_x_ticks(ticks)

    def _build(self, backend: str, width: float | None, height: float | None) -> PanelGrid:
        """Return a new one-cell figure with the canvas drawn in it."""
        validate_choice("backend", backend, BACKENDS)
        builder = MatplotlibFigureBuilder() if backend == "matplotlib" else PlotlyFigureBuilder()
        label = self.label()
        drawn = self.drawn_class()
        if drawn is not None:
            name = drawn.replace("$", r"\$") if backend == "matplotlib" else drawn
            label = f"{label}: P({name})"
        shape = GridShape(
            rows=1,
            cols=1,
            figsize=(width or _WIDTH, height or _HEIGHT),
            col_labels=[self._feature],
            row_labels=[label],
        )
        grid = builder.build(shape)
        self._draw_on(grid.cell(0, 0))
        return grid

    @staticmethod
    def _check_no_cell(row: int | None, target: object) -> None:
        """Raise when a plotly cell is given for a target that has no cells."""
        if row is not None:
            raise ValueError(
                f"row and col only apply to a plotly figure, not to {type(target).__name__}"
            )


def _with_band_mode(layer: Layer, band_mode: str) -> Layer:
    """Return a band layer with ``band_mode`` when its params set no mode; others unchanged."""
    if isinstance(layer, BandLayer) and "mode" not in layer.params():
        return layer.with_params({"mode": band_mode})
    return layer


def _is_plotly_figure(target: object) -> bool:
    """Return whether ``target`` is a plotly figure, without importing plotly when absent."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return False
    return isinstance(target, go.Figure)
