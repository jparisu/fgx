"""Every constant of the paper figures, with the values of the published figures.

The published figures were made by the notebook
``tests/manual/lpdp_paper_experiments.ipynb`` (since replaced by these
scripts). Every value below is the notebook's value, so the scripts draw the
same data, train the same models and lay out the same figures. Where a value
differs from the text of the paper, its comment says so ("the published
figures use ...").

The ``FAST_*`` values replace some of them in ``--fast`` mode: smaller samples,
coarser grids and fixed model hyperparameters instead of the grid search, for
tests and quick previews. A fast figure is not a published figure.
"""

from __future__ import annotations

from math import pi
from typing import Final

# ---- General --------------------------------------------------------------------

SEED: Final[int] = 2
"""Seed of every random draw: the toy datasets, the splits, the folds and the models."""

DEFAULT_OUTPUT_DIR: Final[str] = "paper_figures"
"""Directory the figures are written to, relative to the working directory."""

FIGURE_NAMES: Final[tuple[str, ...]] = (
    "uniform_pdp",
    "non_uniform_pdp",
    "lpdp",
    "all",
    "classification_nonuniform",
    "bikes_all",
    "penguins",
    "bikes_mlp",
    "bikes_knn",
    "penguins_mlp",
    "penguins_knn",
)
"""File names (without ``.png``) of the paper figures, in the order of the paper."""

# ---- Silverman's rule of the published figures ----------------------------------

PUBLISHED_BANDWIDTH_FACTOR: Final[float] = 1.06 / (4.0 / 3.0) ** (1.0 / 5.0)
"""Factor that gives every l-PDP kernel the Silverman width of the published figures.

fgx uses Silverman's exact constant, ``h = (4 / 3) ** (1 / 5) * s * n ** (-1 / 5)``
with ``(4 / 3) ** (1 / 5) ~= 1.0592``; the published figures used the rounded
``1.06``. Every built-in kernel of the scripts (the ``bandwidth_factor`` of each
``ExplanationGridPlot`` and ``NumericalFeatureConfiguration``) multiplies its
width by this factor (``~= 1.0007``), which also sets the KDE line of the
distribution row.
"""

BIKES_HUM_BINS: Final[int] = 13
"""Histogram bins of ``hum``, the bin count of the published figures.

The default histogram has ``round(range / h)`` equal bins, with ``h`` the
Silverman width. The range of the test ``hum`` (seed 2) is 13.497 widths with
the constant ``1.06`` (13 bins) and 13.507 exact widths (14 bins). Every other
histogram of the figures has the same bin count with both constants, and so
have the m-PDP bins of the toy figures.
"""

# ---- Toy datasets ----------------------------------------------------------------

N_SAMPLES: Final[int] = 500
"""Instances of every synthetic dataset."""

STUDY_POINTS: Final[int] = 100
"""Grid values of ``x1`` in the toy figures (curve resolution)."""

MIN: Final[float] = -pi
"""Lower bound of the domain of ``x1`` and ``x2``."""

MAX: Final[float] = pi
"""Upper bound of the domain of ``x1`` and ``x2``."""

XC_STD_DIVISOR: Final[int] = 5
"""*Non-uniform x2*: ``x2`` has standard deviation ``(MAX - MIN) / 5 = 2 pi / 5``."""

XS_STD_DIVISOR: Final[int] = 4
"""*Non-uniform x1*: ``x1`` has standard deviation ``(MAX - MIN) / 4 = pi / 2``.

The published figures use ``pi / 2``; the paper text states ``2 pi / 5`` for
both non-uniform datasets.
"""

CORR_BAND_DIVISOR: Final[int] = 4
"""*Correlation*: ``x2`` lies in a band of half-width ``(MAX - MIN) / 4 = pi / 2`` around ``x1``."""

X2_STD: Final[float] = (MAX - MIN) / XC_STD_DIVISOR
"""Standard deviation of the truncated normal ``x2`` of *Non-uniform x2*."""

X1_STD: Final[float] = (MAX - MIN) / XS_STD_DIVISOR
"""Standard deviation of the truncated normal ``x1`` of *Non-uniform x1*."""

CORR_HALF_WIDTH: Final[float] = (MAX - MIN) / CORR_BAND_DIVISOR
"""Half-width of the band of ``x2`` around ``x1`` in *Correlation*."""

TOY_CLASS_NAMES: Final[tuple[str, str]] = ("pos", "neg")
"""Classes of the toy classifier, in the column order of its probabilities.

The published figures put the positive class first, so it is drawn in the
first (dark blue) color, as the caption of the paper describes. The library's
``toy_classification_model`` uses the order ``negative, positive`` instead.
"""

# ---- Figure layout and text ------------------------------------------------------

COL_WIDTH: Final[float] = 4.0
"""Width of one column, in inches."""

ROW_HEIGHT: Final[float] = 2.2
"""Height of one row, in inches."""

FONT_SIZE: Final[float] = 13
"""Axis labels and tick numbers, in points."""

PANEL_FONT_SIZE: Final[float] = FONT_SIZE + 7
"""Panel letters ``a)``, ``b)``, ... of the toy figures."""

TITLE_FONT_SIZE: Final[float] = FONT_SIZE + 6
"""Column titles of the toy figures."""

LEGEND_FONT_SIZE: Final[float] = FONT_SIZE + 3
"""Legend text (the penguins class legend)."""

HIST_TOP_SPACE: Final[float] = 0.1
"""Headroom above the tallest bar of the distribution row."""

RUG_SIZE: Final[float] = 100.0
"""Marker size of the rug ticks of the distribution row."""

DIST_SHARED_Y: Final[bool] = True
"""Toy figures: the distribution cells of the three datasets share one y range."""

TOY_COL_TITLES: Final[tuple[str, str, str]] = (
    "Non-uniform $x_2$",
    "Non-uniform $x_1$",
    "Correlation",
)
"""Column titles of the toy figures with the three non-uniform datasets."""

TOY_X_MARGIN: Final[float] = 0.05
"""Toy x limits: ``+/- pi * (1 + TOY_X_MARGIN)``."""

AXIS_LABELS: Final[dict[str, str]] = {
    "x1": "$x_1$",
    "x2": "$x_2$",
    "PDP": "PDP",
    "l-PDP-std": "l-PDP ± std",
    "class-dist": "class distribution",
    "PDP-class": "PDP",
    "l-PDP-class": "l-PDP",
    "bill_length_mm": r"\texttt{bill\_length\_mm}",
    "flipper_length_mm": r"\texttt{flipper\_length\_mm}",
    "island": r"\texttt{island}",
    "temp": r"\texttt{temp}",
    "hum": r"\texttt{hum}",
    "mnth": r"\texttt{mnth}",
}
"""Text drawn in place of a feature or technique name."""

FEATURE_TICKS: Final[dict[str, dict[float, str]]] = {
    "mnth": {2: "Feb", 5: "May", 8: "Aug", 11: "Nov"},
}
"""Custom x ticks per feature (every other month for ``mnth``)."""

# ---- Toy curve styling ----------------------------------------------------------

PDP_ICE_ALPHA: Final[float] = 0.15
"""Opacity of the ICE lines."""

MPDP_ICE_ALPHA: Final[float] = 0.55
"""Opacity of the m-ICE lines (short lines, so more opaque)."""

LPDP_ICE_ALPHA: Final[float] = 0.15
"""Opacity of the l-ICE lines."""

LPDP_MIN_WIDTH: Final[float] = 0.2
"""Width of an l-ICE line at zero locality weight."""

LPDP_MAX_WIDTH: Final[float] = 3.5
"""Width of an l-ICE line at full locality weight."""

LPDP_STD_POINT_ALPHA: Final[float] = 0.15
"""Opacity of the data points of the ``l-PDP ± std`` row."""

# ---- Classification -------------------------------------------------------------

WEIGHTED_STACKED: Final[bool] = False
"""Scale the l-PDP stacked areas by the reliability (``False``: areas of height 1)."""

RELIABILITY_UNITS: Final[str] = "relative"
"""Units of the normalization-factor line ``K`` of the distribution row.

The published figures draw ``K / max K``, with its peak at the tallest bar;
fgx draws ``K`` in the units of the bars (the expected count of a bin) by
default.
"""

SHOW_CLASS_STD: Final[bool] = True
"""Toy classification: dashed class boundary +/- std on the l-PDP areas."""

# ---- Real datasets: split and Random Forest grid search -------------------------

REAL_STUDY_POINTS: Final[int] = 120
"""Grid values of every numerical penguins and bike-sharing feature."""

PENGUINS_TEST_SIZE: Final[float] = 1 / 2
"""Penguins test fraction; the explanations use the test part."""

PENGUINS_CV_FOLDS: Final[int] = 5
"""Folds of the penguins cross-validation (stratified, shuffled)."""

PENGUINS_RF_GRID: Final[dict[str, list[int]]] = {
    "n_estimators": list(range(5, 55, 5)),
    "max_depth": [1, 2, 3, 4, 5, 6],
}
"""Penguins Random Forest search space (5 to 50 trees)."""

BIKES_TEST_SIZE: Final[float] = 1 / 3
"""Bike-sharing test fraction; the explanations use the test part."""

BIKES_STRATA: Final[int] = 10
"""The bike-sharing split is stratified on this many quantile bins of the target ``cnt``."""

BIKES_CV_FOLDS: Final[int] = 5
"""Folds of the bike-sharing cross-validation (shuffled)."""

BIKES_RF_GRID: Final[dict[str, list[int | None]]] = {
    "n_estimators": list(range(10, 100, 10)),
    "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, None],
}
"""Bike-sharing Random Forest search space (10 to 90 trees)."""

# ---- Penguins figures -----------------------------------------------------------

PENGUINS_FEATURES: Final[tuple[str, str, str]] = ("bill_length_mm", "flipper_length_mm", "island")
"""Explained penguins features, one per column."""

ISLAND_LAMBDA: Final[float] = 0.1
"""Aitchison-Aitken smoothing of ``island``: same island 0.9, each other island 0.05.

The published figures use ``0.1``; the paper text states ``1/6``.
"""

SHOW_PENGUINS_CLASS_STD: Final[bool] = False
"""Penguins: dashed class boundary +/- std on the stacked areas."""

PENGUINS_LEGEND_CELL: Final[tuple[int, int]] = (0, -1)
"""Cell of the only class legend: first row, last column."""

# ---- Bike-sharing figures -------------------------------------------------------

BIKES_MODEL_FEATURES: Final[tuple[str, ...]] = ("temp", "hum", "windspeed", "yr", "mnth")
"""Model inputs of every bike-sharing model.

The published figures use these five features; the paper text speaks of
twelve weather and calendar features.
"""

BIKES_FEATURES: Final[tuple[str, str, str]] = ("temp", "hum", "mnth")
"""Explained bike-sharing features, one per column."""

BIKES_CYCLIC: Final[dict[str, float]] = {"mnth": 12}
"""Cyclic bike-sharing features and their period (December and January are one month apart)."""

MONTHS: Final[tuple[int, ...]] = tuple(range(1, 13))
"""Grid of ``mnth``: the twelve months, also the twelve histogram bins."""

# ---- Other models (MLP and kNN) -------------------------------------------------

MLP_HIDDEN: Final[tuple[int, int]] = (64, 32)
"""Hidden layer sizes of the MLPs."""

MLP_ALPHA: Final[float] = 1.0
"""L2 regularization of the MLPs."""

MLP_MAX_ITER: Final[int] = 2000
"""Training iterations of the MLPs."""

KNN_NEIGHBORS: Final[int] = 10
"""Neighbors of the kNN models."""

# ---- Fast mode ------------------------------------------------------------------

FAST_N_SAMPLES: Final[int] = 150
"""``--fast``: instances of every synthetic dataset."""

FAST_STUDY_POINTS: Final[int] = 25
"""``--fast``: grid values of ``x1`` in the toy figures."""

FAST_REAL_STUDY_POINTS: Final[int] = 25
"""``--fast``: grid values of every numerical penguins and bike-sharing feature."""

FAST_PENGUINS_RF_PARAMS: Final[dict[str, int]] = {"n_estimators": 20, "max_depth": 4}
"""``--fast``: fixed penguins Random Forest (the grid search picks these values)."""

FAST_BIKES_RF_PARAMS: Final[dict[str, int]] = {"n_estimators": 50, "max_depth": 10}
"""``--fast``: fixed bike-sharing Random Forest (the grid search picks these values)."""

FAST_MLP_MAX_ITER: Final[int] = 200
"""``--fast``: training iterations of the MLPs."""
