"""One function per paper figure, built with the public fgx API.

Every function draws its data, trains its model if it has one, builds the
:class:`~fgx.explaining.ExplanationGridPlot` of the figure, saves it as
``<output_dir>/<name>.png`` (when ``output_dir`` is given) and returns the
matplotlib figure. With ``rng=2`` (:data:`~apps.paper.settings.SEED`) and
``fast=False`` the figures use the data, models and values of the published
figures. ``fast=True`` uses smaller samples, coarser grids and fixed model
hyperparameters (see :mod:`apps.paper.settings`).

Two fgx defaults have changed since the figures were drawn (Silverman's
constant and the units of the normalization factor), so the figures pass three
published choices explicitly: the Silverman constant ``1.06``
(:data:`~apps.paper.settings.PUBLISHED_BANDWIDTH_FACTOR`, the
``bandwidth_factor`` of every grid and feature configuration), the 13 bins of
the ``hum`` histogram (:data:`~apps.paper.settings.BIKES_HUM_BINS`) and the
relative normalization-factor line
(:data:`~apps.paper.settings.RELIABILITY_UNITS`).

Two figure details are set on the matplotlib figure after fgx draws it, as the
published figures did: the toy figures show no axis numbers, span
``+/- pi * (1 + TOY_X_MARGIN)`` and use larger panel letters than column
titles; the two bike-sharing rows share one y range.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy import ndarray
from pandas import DataFrame

from apps.paper.datasets import bikes_split, penguins_split, toy_datasets
from apps.paper.models import (
    ModelReport,
    bikes_predictor,
    fit_bikes_model,
    fit_penguins_model,
    penguins_predictor,
)
from apps.paper.settings import (
    AXIS_LABELS,
    BIKES_CYCLIC,
    BIKES_FEATURES,
    BIKES_HUM_BINS,
    COL_WIDTH,
    DIST_SHARED_Y,
    FAST_N_SAMPLES,
    FAST_REAL_STUDY_POINTS,
    FAST_STUDY_POINTS,
    FEATURE_TICKS,
    FONT_SIZE,
    HIST_TOP_SPACE,
    ISLAND_LAMBDA,
    LEGEND_FONT_SIZE,
    LPDP_ICE_ALPHA,
    LPDP_MAX_WIDTH,
    LPDP_MIN_WIDTH,
    LPDP_STD_POINT_ALPHA,
    MAX,
    MIN,
    MONTHS,
    MPDP_ICE_ALPHA,
    N_SAMPLES,
    PANEL_FONT_SIZE,
    PDP_ICE_ALPHA,
    PENGUINS_FEATURES,
    PENGUINS_LEGEND_CELL,
    PUBLISHED_BANDWIDTH_FACTOR,
    REAL_STUDY_POINTS,
    RELIABILITY_UNITS,
    ROW_HEIGHT,
    RUG_SIZE,
    SHOW_CLASS_STD,
    SHOW_PENGUINS_CLASS_STD,
    STUDY_POINTS,
    TITLE_FONT_SIZE,
    TOY_CLASS_NAMES,
    TOY_COL_TITLES,
    TOY_X_MARGIN,
    WEIGHTED_STACKED,
)
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting.synthetic_scenarios import sigmoid, toy_regression_model
from fgx.explaining import ExplanationGridPlot
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality
from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing import Canvas, MatplotlibCanvas

OutputDir = str | os.PathLike[str] | None
"""Directory of the PNG files; ``None`` returns the figure without saving it."""

FigureFunction = Callable[..., Figure]
"""Signature of a figure function: ``(output_dir=None, *, fast=False, rng=None) -> Figure``."""

_LOGGER = logging.getLogger(__name__)

_NON_UNIFORM = ("non_uniform_x2", "non_uniform_x1", "correlation")
"""Toy datasets of the comparison figures, one per column."""


# ----------------------------------------------------------------------
# Toy figures
# ----------------------------------------------------------------------


def uniform_pdp(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``uniform_pdp``: raw data, PDP/ICE and m-PDP/m-ICE on the uniform dataset.

    Args:
        output_dir: Directory of ``uniform_pdp.png``; ``None`` does not save.
        fast: Smaller sample and coarser grid.
        rng: Random source of the toy datasets (seed ``2`` for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    data = toy_datasets(_toy_samples(fast), rng=rng)["uniform"]
    plot = ExplanationGridPlot(
        _toy_context(data, fast),
        "x1",
        techniques=[
            "raw",
            ("PDP", {"ice_alpha": PDP_ICE_ALPHA}),
            ("m-PDP", {"ice_alpha": MPDP_ICE_ALPHA}),
        ],
        bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR,
        **_toy_options(),
        **_layout(rows=4),
    )
    _strip_toy_axes(plot, rows=3)
    return _save(plot, output_dir, "uniform_pdp")


def non_uniform_pdp(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``non_uniform_pdp``: PDP/ICE and m-PDP/m-ICE on the three non-uniform datasets.

    Args:
        output_dir: Directory of ``non_uniform_pdp.png``; ``None`` does not save.
        fast: Smaller samples and coarser grid.
        rng: Random source of the toy datasets (seed ``2`` for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    datasets = toy_datasets(_toy_samples(fast), rng=rng)
    plot = ExplanationGridPlot(
        {name: _toy_context(datasets[name], fast) for name in _NON_UNIFORM},
        "x1",
        techniques=[
            "raw",
            ("PDP", {"ice_alpha": PDP_ICE_ALPHA}),
            ("m-PDP", {"ice_alpha": MPDP_ICE_ALPHA}),
        ],
        cols="dataset",
        **_comparison_options(datasets["uniform"]),
        bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR,
        **_toy_options(),
        **_layout(rows=4),
    )
    _strip_toy_axes(plot, rows=3)
    return _save(plot, output_dir, "non_uniform_pdp")


def lpdp(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``lpdp``: l-PDP/l-ICE and the l-PDP bands on the three non-uniform datasets.

    Args:
        output_dir: Directory of ``lpdp.png``; ``None`` does not save.
        fast: Smaller samples and coarser grid.
        rng: Random source of the toy datasets (seed ``2`` for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    datasets = toy_datasets(_toy_samples(fast), rng=rng)
    plot = ExplanationGridPlot(
        {name: _toy_context(datasets[name], fast) for name in _NON_UNIFORM},
        "x1",
        techniques=[
            "raw",
            (
                "l-PDP",
                {
                    "ice_alpha": LPDP_ICE_ALPHA,
                    "ice_min_width": LPDP_MIN_WIDTH,
                    "ice_max_width": LPDP_MAX_WIDTH,
                },
            ),
            ("l-PDP-std", {"show_points": True, "point_alpha": LPDP_STD_POINT_ALPHA}),
        ],
        cols="dataset",
        distribution_pdf=True,
        **_comparison_options(datasets["uniform"]),
        bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR,
        **_toy_options(),
        **_layout(rows=4),
    )
    _strip_toy_axes(plot, rows=3)
    return _save(plot, output_dir, "lpdp")


def all_techniques(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``all``: PDP, m-PDP and l-PDP over the data of the three non-uniform datasets.

    Args:
        output_dir: Directory of ``all.png``; ``None`` does not save.
        fast: Smaller samples and coarser grid.
        rng: Random source of the toy datasets (seed ``2`` for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    datasets = toy_datasets(_toy_samples(fast), rng=rng)
    plot = ExplanationGridPlot(
        {name: _toy_context(datasets[name], fast) for name in _NON_UNIFORM},
        "x1",
        techniques=["all"],
        cols="dataset",
        distribution_pdf=True,
        **_comparison_options(datasets["uniform"]),
        bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR,
        **_toy_options(),
        **_layout(rows=2),
    )
    _strip_toy_axes(plot, rows=1)
    return _save(plot, output_dir, "all")


def classification_nonuniform(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``classification_nonuniform``: PDP and l-PDP of the toy classifier.

    The classifier returns ``s(g)`` for ``pos`` and ``1 - s(g)`` for ``neg``,
    with ``g(x1, x2) = sin(x1) + x2`` and ``s`` the sigmoid.

    Args:
        output_dir: Directory of ``classification_nonuniform.png``; ``None``
            does not save.
        fast: Smaller samples and coarser grid.
        rng: Random source of the toy datasets (seed ``2`` for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    datasets = toy_datasets(_toy_samples(fast), rng=rng)
    plot = ExplanationGridPlot(
        {name: _toy_classification_context(datasets[name], fast) for name in _NON_UNIFORM},
        "x1",
        techniques=[
            "raw",
            "PDP-class",
            (
                "l-PDP-class",
                {"scale_by_reliability": WEIGHTED_STACKED, "show_boundary_std": SHOW_CLASS_STD},
            ),
        ],
        cols="dataset",
        distribution_reliability=not WEIGHTED_STACKED,
        reliability_units=RELIABILITY_UNITS,
        distribution_shared_y=DIST_SHARED_Y,
        column_titles=list(TOY_COL_TITLES),
        bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR,
        **_toy_options(),
        **_layout(rows=4),
    )
    _strip_toy_axes(plot, rows=3)
    return _save(plot, output_dir, "classification_nonuniform")


def toy_classifier(features: DataFrame | ndarray) -> ndarray:
    """Return the probabilities ``[s(g), 1 - s(g)]`` of the classes ``pos`` and ``neg``.

    Args:
        features: Dataframe with columns ``x1`` and ``x2``, or an array whose
            first two columns are ``x1`` and ``x2``.

    Returns:
        Float array of shape ``(n, 2)``.

    Raises:
        ValueError: If ``features`` does not provide ``x1`` and ``x2``.
    """
    positive = sigmoid(toy_regression_model(features))
    return np.column_stack((positive, 1.0 - positive))


# ----------------------------------------------------------------------
# Real-data figures
# ----------------------------------------------------------------------


def bikes_all(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``bikes_all``: PDP/ICE and l-PDP of the bike-sharing Random Forest.

    Args:
        output_dir: Directory of ``bikes_all.png``; ``None`` does not save.
        fast: Fixed hyperparameters instead of the grid search, coarser grids.
        rng: Random source of the split, the folds and the model (seed ``2``
            for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    return _bikes_figure("random_forest", "bikes_all", output_dir, fast=fast, rng=rng)


def bikes_mlp(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``bikes_mlp``: the ``bikes_all`` grid for a multilayer perceptron.

    Args:
        output_dir: Directory of ``bikes_mlp.png``; ``None`` does not save.
        fast: Fewer training iterations, coarser grids.
        rng: Random source of the split, the folds and the model (seed ``2``
            for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    return _bikes_figure("mlp", "bikes_mlp", output_dir, fast=fast, rng=rng)


def bikes_knn(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``bikes_knn``: the ``bikes_all`` grid for a k-nearest-neighbors regressor.

    Args:
        output_dir: Directory of ``bikes_knn.png``; ``None`` does not save.
        fast: Coarser grids, no cross-validation.
        rng: Random source of the split and the folds (seed ``2`` for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    return _bikes_figure("knn", "bikes_knn", output_dir, fast=fast, rng=rng)


def penguins(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``penguins``: class distribution, PDP and l-PDP of the penguins Random Forest.

    Args:
        output_dir: Directory of ``penguins.png``; ``None`` does not save.
        fast: Fixed hyperparameters instead of the grid search, coarser grids.
        rng: Random source of the split, the folds and the model (seed ``2``
            for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    return _penguins_figure("random_forest", "penguins", output_dir, fast=fast, rng=rng)


def penguins_mlp(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``penguins_mlp``: the ``penguins`` grid for a multilayer perceptron.

    Args:
        output_dir: Directory of ``penguins_mlp.png``; ``None`` does not save.
        fast: Fewer training iterations, coarser grids.
        rng: Random source of the split, the folds and the model (seed ``2``
            for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    return _penguins_figure("mlp", "penguins_mlp", output_dir, fast=fast, rng=rng)


def penguins_knn(
    output_dir: OutputDir = None, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> Figure:
    """Draw ``penguins_knn``: the ``penguins`` grid for a k-nearest-neighbors classifier.

    Args:
        output_dir: Directory of ``penguins_knn.png``; ``None`` does not save.
        fast: Coarser grids, no cross-validation.
        rng: Random source of the split and the folds (seed ``2`` for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    return _penguins_figure("knn", "penguins_knn", output_dir, fast=fast, rng=rng)


FIGURES: Mapping[str, FigureFunction] = {
    "uniform_pdp": uniform_pdp,
    "non_uniform_pdp": non_uniform_pdp,
    "lpdp": lpdp,
    "all": all_techniques,
    "classification_nonuniform": classification_nonuniform,
    "bikes_all": bikes_all,
    "penguins": penguins,
    "bikes_mlp": bikes_mlp,
    "bikes_knn": bikes_knn,
    "penguins_mlp": penguins_mlp,
    "penguins_knn": penguins_knn,
}
"""Figure function of each paper figure, by file name, in the order of the paper."""


def make_figure(
    name: str,
    output_dir: OutputDir = None,
    *,
    fast: bool = False,
    rng: RandomGenerator | int | None = None,
) -> Figure:
    """Draw one paper figure by its file name.

    Args:
        name: One of :data:`~apps.paper.settings.FIGURE_NAMES`, e.g. ``"lpdp"``.
        output_dir: Directory of ``<name>.png``; ``None`` does not save.
        fast: Smaller samples, coarser grids and fixed model hyperparameters.
        rng: Random source (seed ``2`` for the paper).

    Returns:
        The matplotlib figure.

    Raises:
        ValueError: If ``name`` is not a paper figure.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    function = FIGURES.get(name)
    if function is None:
        raise ValueError(f"unknown figure {name!r}; choose one of {list(FIGURES)}")
    return function(output_dir, fast=fast, rng=rng)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _toy_samples(fast: bool) -> int:
    """Return the size of every toy dataset."""
    return FAST_N_SAMPLES if fast else N_SAMPLES


def _toy_x1(fast: bool) -> NumericalFeatureConfiguration:
    """Return the ``x1`` grid of every toy figure: evenly spaced over the whole domain.

    Every column then evaluates the curves over ``[MIN, MAX]``, wherever the
    samples of its dataset fall.
    """
    points = FAST_STUDY_POINTS if fast else STUDY_POINTS
    return NumericalFeatureConfiguration(
        "x1", np.linspace(MIN, MAX, points), bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR
    )


def _toy_context(data: DataFrame, fast: bool) -> ExplanationContext:
    """Return the explanation context of ``g(x1, x2) = sin(x1) + x2`` on ``data``."""
    base = RegressionBaseConfiguration(toy_regression_model, data)
    return ExplanationContext(ConfigurationContext(base, [_toy_x1(fast)]))


def _toy_classification_context(data: DataFrame, fast: bool) -> ExplanationContext:
    """Return the explanation context of :func:`toy_classifier` on ``data``."""
    base = ClassificationBaseConfiguration(toy_classifier, data, class_names=list(TOY_CLASS_NAMES))
    return ExplanationContext(ConfigurationContext(base, [_toy_x1(fast)]))


def _comparison_options(uniform: DataFrame) -> dict[str, Any]:
    """Return the options shared by the comparison figures of the non-uniform datasets.

    Every column bins ``x1`` with the bin count of the uniform dataset over
    the whole domain, so the m-PDP and the histogram of the three columns use
    the same bins.
    """
    silverman = BinLimits.from_silverman_bins(uniform[["x1"]].to_numpy(dtype=float))
    edges = np.linspace(MIN, MAX, len(silverman.limits[0]))
    marginal = MarginalLocality([edges], dimension_independence="multiplication")
    return {
        "localities": {"marginal": marginal},
        "feature_bins": {"x1": list(edges)},
        "distribution_shared_y": DIST_SHARED_Y,
        "column_titles": list(TOY_COL_TITLES),
    }


def _toy_options() -> dict[str, Any]:
    """Return the panel letters and title size of the toy figures."""
    return {"panel_labels": True, "title_font_size": TITLE_FONT_SIZE}


def _layout(rows: int, legend_cell: tuple[int, int] | None = None) -> dict[str, Any]:
    """Return the size, fonts, labels and distribution style of a figure with ``rows`` rows.

    ``legend_cell`` is passed explicitly (``None``: each technique keeps its own
    legend, as in the published figures) so later library defaults never change them.
    """
    return {
        "legend_cell": legend_cell,
        "width": 3 * COL_WIDTH,
        "height": rows * ROW_HEIGHT,
        "top_space_factor": HIST_TOP_SPACE,
        "rug_size": RUG_SIZE,
        "axis_font_size": FONT_SIZE,
        "legend_font_size": LEGEND_FONT_SIZE,
        "axis_labels": AXIS_LABELS,
        "feature_ticks": FEATURE_TICKS,
    }


def _strip_toy_axes(plot: ExplanationGridPlot, rows: int) -> None:
    """Remove the axis numbers of a toy figure, fit its x range and size its panel letters.

    Args:
        plot: The toy grid plot.
        rows: Number of main rows (without the distribution row).
    """
    limit = MAX * (1.0 + TOY_X_MARGIN)
    for axes in _figure(plot).get_axes():
        axes.set_xlim(-limit, limit)
        axes.set_xticks([])
        axes.set_yticks([])
    panel = plot.panel()
    first_column = [panel.cell(row, 0) for row in range(rows)] + [panel.distribution_cell(0)]
    for canvas in first_column:
        _axes(canvas).yaxis.label.set_fontsize(PANEL_FONT_SIZE)


def _penguins_figure(
    kind: str,
    name: str,
    output_dir: OutputDir,
    *,
    fast: bool,
    rng: RandomGenerator | int | None,
) -> Figure:
    """Train a penguins classifier and draw its grid on the test part."""
    split = penguins_split(rng=rng)
    model, report = fit_penguins_model(kind, split, fast=fast, rng=rng)
    _log_report(name, kind, report)
    base = ClassificationBaseConfiguration(
        penguins_predictor(model), split[1], class_names=[str(label) for label in model.classes_]
    )
    plot = ExplanationGridPlot(
        ExplanationContext(ConfigurationContext(base)),
        list(PENGUINS_FEATURES),
        techniques=[
            "class-dist",
            ("PDP-class", {"show_boundary_std": SHOW_PENGUINS_CLASS_STD}),
            (
                "l-PDP-class",
                {
                    "scale_by_reliability": WEIGHTED_STACKED,
                    "show_boundary_std": SHOW_PENGUINS_CLASS_STD,
                    # Each island violin: the kernel-weighted predictions of every penguin.
                    "categorical_weighted": True,
                },
            ),
        ],
        distribution_reliability=not WEIGHTED_STACKED,
        reliability_units=RELIABILITY_UNITS,
        categorical_features=["island"],
        categorical_smoothing={"island": ISLAND_LAMBDA},
        grid_size=FAST_REAL_STUDY_POINTS if fast else REAL_STUDY_POINTS,
        # Every column is another feature and the island bars are counts.
        shared_y=False,
        bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR,
        **_layout(rows=4, legend_cell=PENGUINS_LEGEND_CELL),
    )
    return _save(plot, output_dir, name)


def _bikes_figure(
    kind: str,
    name: str,
    output_dir: OutputDir,
    *,
    fast: bool,
    rng: RandomGenerator | int | None,
) -> Figure:
    """Train a bike-sharing regressor and draw its grid on the test part."""
    split = bikes_split(rng=rng)
    model, report = fit_bikes_model(kind, split, fast=fast, rng=rng)
    _log_report(name, kind, report)
    base = RegressionBaseConfiguration(bikes_predictor(model), split[1])
    # The twelve months, with the kernel distance wrapping around December-January.
    month = NumericalFeatureConfiguration(
        "mnth",
        np.asarray(MONTHS, dtype=float),
        period=BIKES_CYCLIC["mnth"],
        bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR,
    )
    techniques: list[str | tuple[str, dict[str, Any]]] = [
        ("PDP", {"show_points": True}),
        ("l-PDP-std", {"show_points": True}),
    ]
    plot = ExplanationGridPlot(
        ExplanationContext(ConfigurationContext(base, [month])),
        list(BIKES_FEATURES),
        techniques=techniques,
        distribution_pdf=True,
        feature_bins={"mnth": len(MONTHS), "hum": BIKES_HUM_BINS},
        bandwidth_factor=PUBLISHED_BANDWIDTH_FACTOR,
        grid_size=FAST_REAL_STUDY_POINTS if fast else REAL_STUDY_POINTS,
        **_layout(rows=3),
    )
    _share_rows_y(plot, rows=len(techniques), cols=len(BIKES_FEATURES))
    return _save(plot, output_dir, name)


def _share_rows_y(plot: ExplanationGridPlot, rows: int, cols: int) -> None:
    """Give every main cell one y range, so PDP and l-PDP read on the same scale.

    ``ExplanationGridPlot`` shares the y axis within a row only; the
    distribution row keeps its own range.
    """
    panel = plot.panel()
    cells = [_axes(panel.cell(row, col)) for row in range(rows) for col in range(cols)]
    low = min(axes.get_ylim()[0] for axes in cells)
    high = max(axes.get_ylim()[1] for axes in cells)
    for axes in cells:
        axes.set_ylim(low, high)


def _log_report(name: str, kind: str, report: ModelReport) -> None:
    """Log the scores and selected hyperparameters of a figure's model."""
    values = ", ".join(
        f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
        for key, value in report.items()
        if value is not None or key != "cv_score"
    )
    _LOGGER.info("%s (%s): %s", name, kind, values)


def _figure(plot: ExplanationGridPlot) -> Figure:
    """Return the matplotlib figure of a grid plot."""
    figure = plot.figure
    if not isinstance(figure, Figure):
        raise TypeError("the paper figures use the matplotlib backend")
    return figure


def _axes(canvas: Canvas | None) -> Axes:
    """Return the matplotlib axes of a grid cell."""
    if not isinstance(canvas, MatplotlibCanvas):
        raise TypeError("the paper figures use the matplotlib backend")
    return canvas.ax()


def _save(plot: ExplanationGridPlot, output_dir: OutputDir, name: str) -> Figure:
    """Save the figure as ``<output_dir>/<name>.png`` when a directory is given."""
    figure = _figure(plot)
    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        plot.save(directory / f"{name}.png")
    return figure
