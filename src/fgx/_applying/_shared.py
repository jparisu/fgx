"""Package-private constants and helpers of :mod:`fgx._applying`.

The groups are:

- the choices and limits of the application settings, shared by
  :class:`~fgx._applying.ApplicationConfiguration.ApplicationConfiguration`, the
  options of the web app and the command line;
- the techniques offered per task, the labels of the model presets and of the
  bundled datasets;
- the column rules: which columns hold categories, which wrap around a period
  and which task a target calls for;
- :class:`RunPlan`, every setting a run resolved, from which the equivalent
  Python script is written;
- conversion of values into JSON-ready values.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
from pandas import DataFrame, Series
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from fgx.datasetting import DatasetAsset, DatasetMetadata, load_dataset
from fgx.datasetting.dataset_catalog import dataset_class
from fgx.mathing.localiting.kerneling import (
    DegeneratedKernel,
    EpanechnikovKernel,
    NormalizedGaussianKernel,
    TriangularKernel,
    UniformKernel,
)
from fgx.mathing.randoming import RandomGenerator

TASKS: tuple[str, ...] = ("auto", "regression", "classification")
"""Values of the ``task`` setting; ``"auto"`` picks one from the target column."""

PROBLEM_TYPES: tuple[str, ...] = ("regression", "classification")
"""Tasks a model is trained for."""

MISSING_STRATEGIES: tuple[str, ...] = ("impute", "drop")
"""Values of the ``missing`` setting (see :class:`~fgx.datasetting.DatasetPipeline`)."""

EXPLAIN_SPLITS: tuple[str, ...] = ("test", "train", "all")
"""Rows the explanations average over."""

MEDIA_TYPES: Mapping[str, str] = {
    "png": "image/png",
    "svg": "image/svg+xml",
    "pdf": "application/pdf",
    "html": "text/html",
}
"""Media type of each figure format. ``html`` uses the plotly backend."""

FORMATS: tuple[str, ...] = tuple(MEDIA_TYPES)
"""Figure formats a run can write."""

CLASSIFICATION_MAX_LEVELS = 10
"""A numeric target with at most this many distinct integer values is a class label."""

MAX_CLASSES = 50
"""Largest number of classes of a classification target."""

MAX_SEED = 2**32 - 1
"""Largest seed (NumPy's legacy seeding accepts ``[0, 2**32 - 1]``)."""

AUTO_FEATURES = 3
"""Number of features explained when none is chosen."""

MAX_EXPLAINED_CATEGORIES = 50
"""Largest number of categories of an explained categorical feature."""

DEFAULT_TABLE_NAME = "data.csv"
"""File name of an uploaded table when none is given."""

KERNELS: Mapping[str, type[DegeneratedKernel]] = {
    "gaussian": NormalizedGaussianKernel,
    "epanechnikov": EpanechnikovKernel,
    "triangular": TriangularKernel,
    "uniform": UniformKernel,
}
"""Kernel of the l-PDP by its name in the command line and the web app.

``"gaussian"`` is the paper's normalized Gaussian; the others are the
bounded-support kernels.
"""

KERNEL_TECHNIQUES = frozenset({"l-PDP", "l-PDP-std", "all", "l-PDP-class"})
"""Techniques that draw the kernel-weighted l-PDP."""

CATEGORICAL_ONLY_TECHNIQUES = frozenset({"class-violin", "class-box"})
"""Techniques that only draw categorical features."""

ONE_CLASS_TECHNIQUES = frozenset({"PDP", "m-PDP", "l-PDP", "l-PDP-std", "all", "raw"})
"""Techniques that draw a single class of a classifier (the others draw every class)."""

TECHNIQUES: Mapping[str, tuple[tuple[str, str, bool], ...]] = {
    "regression": (
        ("PDP", "PDP", True),
        ("m-PDP", "m-PDP", True),
        ("l-PDP", "l-PDP", True),
        ("l-PDP-std", "l-PDP with spread bands", False),
        ("all", "PDP, m-PDP and l-PDP together", False),
        ("raw", "Prediction of each row", False),
    ),
    "classification": (
        ("class-dist", "Class densities", True),
        ("PDP-class", "Stacked class PDP", True),
        ("l-PDP-class", "Stacked class l-PDP", True),
        ("class-violin", "Class probabilities per category (violins)", False),
        ("class-box", "Class probabilities per category (boxes)", False),
        ("PDP", "PDP of one class", False),
        ("m-PDP", "m-PDP of one class", False),
        ("l-PDP", "l-PDP of one class", False),
        ("l-PDP-std", "l-PDP of one class with spread bands", False),
        ("all", "PDP, m-PDP and l-PDP of one class", False),
        ("raw", "Probability of one class for each row", False),
    ),
}
"""Techniques offered per task: ``(technique name, label, used by default)``."""

TECHNIQUE_ROWS: Mapping[str, list[Any]] = {
    "PDP": ["ICE", "PDP"],
    "m-PDP": ["m-ICE", "m-PDP"],
    "l-PDP": ["l-ICE", "l-PDP"],
    "l-PDP-std": ["l-PDP-std", "l-PDP"],
    "all": [("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"],
    "raw": ["raw"],
    "class-dist": ["class-dist"],
    "PDP-class": ["PDP-class"],
    "l-PDP-class": ["l-PDP-class"],
    "class-violin": ["class-violin"],
    "class-box": ["class-box"],
}
"""The grid row each technique draws: layer registry names, drawn in one cell in order."""

TECHNIQUE_ALIASES: Mapping[str, tuple[str, ...]] = {"all": ("comparison",)}
"""Other names of the techniques that are not a layer name; the others take the layer aliases."""

MODEL_LABELS: Mapping[str, str] = {
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "knn": "k-nearest neighbors",
    "mlp": "Neural network (MLP)",
    "linear": "Linear model (ridge / logistic regression)",
}
"""Readable names of the model presets."""

PAPER_FEATURES: Mapping[str, tuple[str, ...]] = {
    "bike_sharing": ("temp", "hum", "mnth"),
    "penguins": ("bill_length_mm", "flipper_length_mm", "island"),
}
"""Features the paper explains for its real datasets, used when none is chosen."""

DATASET_LABELS: Mapping[str, str] = {
    "bike_sharing": "Bike sharing",
    "penguins": "Palmer penguins",
}
"""Readable names of the bundled datasets that differ from their capitalized name."""


@dataclass(frozen=True)
class TablePlan:
    """The data steps a run resolved, in the order the run applies them.

    Args:
        dataset: Bundled dataset name, or ``None`` for a table.
        dataset_takes_rng: Whether the bundled dataset is generated from the
            run's random generator.
        table_path: Path of the CSV file the script reads for a table.
        drop_columns: Columns removed first.
        target: Target column.
        drops_missing_target: Whether rows without a target are removed.
        sample_rows: Number of rows kept by the random sample before fitting, or
            ``None`` when every row is kept.
        integer_target: Whether a float class label column is cast to integers.
        problem_type: ``"regression"`` or ``"classification"``.
        dataset_name: Name given to the dataset asset.
        class_names: Class names of the dataset asset, or ``None``.
        categorical_columns: Feature columns that hold categories.
        numeric_categorical: The numeric ones among them, which the model
            one-hot encodes as well.
        cyclic_columns: Period of each cyclic feature column.
        credit: Credit of a bundled dataset; empty for a table.
    """

    dataset: str | None
    dataset_takes_rng: bool
    table_path: str
    drop_columns: tuple[str, ...]
    target: str
    drops_missing_target: bool
    sample_rows: int | None
    integer_target: bool
    problem_type: str
    dataset_name: str
    class_names: tuple[str, ...] | None
    categorical_columns: tuple[str, ...]
    numeric_categorical: tuple[str, ...]
    cyclic_columns: Mapping[str, float]
    credit: str


@dataclass(frozen=True)
class RunPlan:
    """Every setting a run resolved, in the order the run applies them.

    The application runner builds it while it works, and
    :func:`~fgx._applying._code_writing.application_code` writes the equivalent
    Python script from it: both pass the arguments of :func:`builder_options`,
    :func:`pipeline_options`, :func:`plot_options` and :func:`export_options`.

    Args:
        seed: Seed of the run's :class:`~fgx.mathing.randoming.RandomGenerator`.
        table: The data steps.
        model: Model preset.
        scale_numeric: Scaling choice of the preset (``None``: preset default).
        model_parameters: Hyperparameters that override the preset defaults.
        test_size: Fraction of held-out rows.
        missing: ``"impute"`` or ``"drop"``.
        explain_split: Rows explained: ``"test"``, ``"train"`` or ``"all"``.
        explain_rows: Number of rows kept by the random sample of the explained
            rows, or ``None`` when every row is explained.
        features: Explained features.
        techniques: Technique names.
        categorical_smoothing: Aitchison-Aitken smoothing of the categorical kernel.
        grid_size: Number of grid values of a numerical feature.
        kernel: Base kernel of the l-PDP.
        bandwidth_factor: Factor applied to the Silverman widths.
        class_name: Class drawn by the one-class techniques, or ``None``.
        distribution: Whether the distribution row is drawn.
        width: Figure width in inches, or ``None``.
        height: Figure height in inches, or ``None``.
        format: Figure format.
        dpi: Resolution of raster figures.
        figure_path: Path of the figure the script writes.
    """

    seed: int
    table: TablePlan
    model: str
    scale_numeric: bool | None
    model_parameters: Mapping[str, Any]
    test_size: float
    missing: str
    explain_split: str
    explain_rows: int | None
    features: tuple[str, ...]
    techniques: tuple[str, ...]
    categorical_smoothing: float
    grid_size: int
    kernel: str
    bandwidth_factor: float
    class_name: str | None
    distribution: bool
    width: float | None
    height: float | None
    format: str
    dpi: int
    figure_path: str

    @property
    def backend(self) -> str:
        """Return the plot backend: ``"plotly"`` for HTML, ``"matplotlib"`` otherwise."""
        return "plotly" if self.format == "html" else "matplotlib"

    @property
    def explained_categorical(self) -> tuple[str, ...]:
        """Return the explained features drawn as categories."""
        return tuple(name for name in self.features if name in self.table.categorical_columns)

    @property
    def explained_cyclic(self) -> dict[str, float]:
        """Return the period of each explained cyclic feature."""
        return {
            name: self.table.cyclic_columns[name]
            for name in self.features
            if name in self.table.cyclic_columns
        }


def builder_options(
    table: TablePlan, scale_numeric: bool | None, model_parameters: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the keyword arguments of ``SklearnModelBuilder.from_preset`` besides ``rng``.

    Args:
        table: The data steps, which give the numeric categorical columns.
        scale_numeric: Scaling choice (``None``: preset default).
        model_parameters: Hyperparameters that override the preset defaults.

    Returns:
        ``categorical_features`` and ``scale_numeric`` when they are set, then
        the hyperparameters.
    """
    options: dict[str, Any] = {}
    if table.numeric_categorical:
        options["categorical_features"] = list(table.numeric_categorical)
    if scale_numeric is not None:
        options["scale_numeric"] = scale_numeric
    options.update(model_parameters)
    return options


def pipeline_options(test_size: float, missing: str) -> dict[str, Any]:
    """Return the keyword arguments of ``DatasetPipeline`` besides ``rng``.

    Args:
        test_size: Fraction of held-out rows.
        missing: ``"impute"`` or ``"drop"``.

    Returns:
        ``test_size`` and ``missing``.
    """
    return {"test_size": test_size, "missing": missing}


def plot_options(plan: RunPlan) -> dict[str, Any]:
    """Return the keyword arguments of ``ExplanationGridPlot.from_default`` besides the features.

    Arguments equal to the plot defaults are left out, except ``techniques``
    (one row per technique, see :data:`TECHNIQUE_ROWS`) and ``grid_size``.
    The kernel is its class (see :data:`KERNELS`). When the figure mixes
    categorical and numerical features, ``class-dist`` draws the class shares
    of each category instead of its counts: the row shares one y range, on
    which the counts would flatten the numerical densities (they peak at 1).

    Args:
        plan: The run.

    Returns:
        The keyword arguments.
    """
    mixed = 0 < len(plan.explained_categorical) < len(plan.features)
    techniques: list[list[Any]] = [
        [("class-dist", {"categorical_counts": False})]
        if mixed and name == "class-dist"
        else list(TECHNIQUE_ROWS[name])
        for name in plan.techniques
    ]
    options: dict[str, Any] = {"techniques": techniques}
    if plan.explained_categorical:
        options["categorical_features"] = list(plan.explained_categorical)
        options["categorical_smoothing"] = plan.categorical_smoothing
    if plan.explained_cyclic:
        options["cyclic_features"] = plan.explained_cyclic
    options["grid_size"] = plan.grid_size
    optional = {
        "kernel": (KERNELS[plan.kernel], NormalizedGaussianKernel),
        "bandwidth_factor": (plan.bandwidth_factor, 1.0),
        "class_selector": (plan.class_name, None),
        "distribution": (plan.distribution, True),
        "width": (plan.width, None),
        "height": (plan.height, None),
        "backend": (plan.backend, "matplotlib"),
    }
    options.update({name: value for name, (value, default) in optional.items() if value != default})
    return options


def export_options(plan: RunPlan) -> dict[str, Any]:
    """Return the keyword arguments of ``ExplanationGridPlot.to_bytes`` besides the format.

    Args:
        plan: The run.

    Returns:
        ``dpi`` for a matplotlib figure; nothing for HTML.
    """
    return {} if plan.backend == "plotly" else {"dpi": plan.dpi}


def technique_names(problem_type: str) -> tuple[str, ...]:
    """Return the techniques offered for a task.

    Args:
        problem_type: ``"regression"`` or ``"classification"``.

    Returns:
        The registry names, in display order.
    """
    return tuple(name for name, _, _ in TECHNIQUES[problem_type])


def default_techniques(problem_type: str) -> tuple[str, ...]:
    """Return the techniques a task uses when none is chosen.

    Args:
        problem_type: ``"regression"`` or ``"classification"``.

    Returns:
        ``("PDP", "m-PDP", "l-PDP")`` for regression and
        ``("class-dist", "PDP-class", "l-PDP-class")`` for classification.
    """
    return tuple(name for name, _, default in TECHNIQUES[problem_type] if default)


def check_techniques(techniques: Sequence[str], problem_type: str) -> None:
    """Raise when a technique is not offered for a task.

    Args:
        techniques: Canonical technique names.
        problem_type: ``"regression"`` or ``"classification"``.

    Raises:
        ValueError: If a technique only applies to the other task.
    """
    offered = technique_names(problem_type)
    wrong = [name for name in techniques if name not in offered]
    if wrong:
        raise ValueError(
            f"{wrong} are not {problem_type} techniques; choose among {', '.join(offered)}"
        )


def model_label(preset: str) -> str:
    """Return the readable name of a model preset.

    Args:
        preset: Preset name, for example ``"random_forest"``.

    Returns:
        The label, or the capitalized name for a preset without one.
    """
    return MODEL_LABELS.get(preset, preset.replace("_", " ").capitalize())


def dataset_label(name: str) -> str:
    """Return the readable name of a bundled dataset.

    Args:
        name: Dataset name, for example ``"bike_sharing"``.

    Returns:
        The label, or the capitalized name for a dataset without one.
    """
    return DATASET_LABELS.get(name, name.replace("_", " ").capitalize())


def bundled_takes_rng(name: str) -> bool:
    """Return whether a bundled dataset is generated from a random generator.

    Args:
        name: Dataset name.

    Returns:
        ``True`` when the asset constructor takes an ``rng`` argument.

    Raises:
        ValueError: If the name is unknown.
    """
    return "rng" in inspect.signature(dataset_class(name)).parameters


def load_bundled(name: str, rng: RandomGenerator) -> DatasetAsset:
    """Instantiate a bundled dataset, drawing a generated one from ``rng``.

    Args:
        name: Dataset name.
        rng: Random generator of a generated dataset (unused otherwise).

    Returns:
        The dataset asset.

    Raises:
        ValueError: If the name is unknown.
    """
    if bundled_takes_rng(name):
        return load_dataset(name, rng=rng)
    return load_dataset(name)


def is_text_column(column: Series) -> bool:
    """Return whether a column holds text, booleans or categories instead of numbers.

    Args:
        column: A table column.

    Returns:
        ``True`` for string, object, ``category`` and boolean columns.
    """
    return bool(is_bool_dtype(column) or not is_numeric_dtype(column))


def holds_integers(column: Series) -> bool:
    """Return whether every observed value of a numeric column is a whole number.

    Args:
        column: A numeric column.

    Returns:
        ``True`` when the non-missing values are whole numbers.
    """
    values = np.asarray(column.dropna(), dtype=float)
    return bool(np.all(np.isfinite(values)) and np.all(values == np.round(values)))


def guess_problem_type(column: Series) -> str:
    """Return the task a target column calls for.

    Text columns and numeric columns with at most
    :data:`CLASSIFICATION_MAX_LEVELS` distinct whole-number values are class
    labels; any other column is a regression target. The web app uses the
    same rule.

    Args:
        column: The target column.

    Returns:
        ``"classification"`` or ``"regression"``.
    """
    if is_text_column(column):
        return "classification"
    if holds_integers(column) and column.nunique(dropna=True) <= CLASSIFICATION_MAX_LEVELS:
        return "classification"
    return "regression"


def class_labels(column: Series) -> list[str] | None:
    """Return the class names a model trained on a target column reports.

    They are the distinct observed values in sorted order, as text. Whole-number
    floats are written as integers (``2.0`` becomes ``"2"``), as a run casts
    them to integers before training.

    Args:
        column: A target column.

    Returns:
        The class names, or ``None`` when the column has more than
        :data:`MAX_CLASSES` distinct values or none.
    """
    observed = column.dropna()
    distinct = int(observed.nunique())
    if distinct == 0 or distinct > MAX_CLASSES:
        return None
    if is_text_column(column):
        return sorted({str(value) for value in observed})
    values = np.unique(observed.to_numpy(dtype=float))
    if holds_integers(observed):
        return [str(int(value)) for value in values]
    return [str(float(value)) for value in values]


def infer_column_types(
    frame: DataFrame, metadata: DatasetMetadata | None
) -> tuple[list[str], dict[str, float]]:
    """Return the categorical and the cyclic columns of a table.

    Text columns are always categorical. A bundled dataset adds the categorical
    and cyclic features of its metadata. A table without metadata also treats
    as categorical every numeric column with at most two distinct whole-number
    values (``0`` / ``1`` flags).

    Args:
        frame: The table.
        metadata: Metadata of a bundled dataset, or ``None``.

    Returns:
        ``(categorical columns in table order, period of each cyclic column)``.
    """
    names = [str(column) for column in frame.columns]
    if metadata is None:
        categorical = [name for name in names if _upload_categorical(frame[name])]
        return categorical, {}
    declared = set(metadata.categorical_features)
    categorical = [name for name in names if name in declared or is_text_column(frame[name])]
    cyclic = {
        name: float(period)
        for name, period in metadata.cyclic_features.items()
        if name in names and not is_text_column(frame[name]) and name not in categorical
    }
    return categorical, cyclic


def _upload_categorical(column: Series) -> bool:
    """Return whether a column of a table without metadata looks categorical."""
    if is_text_column(column):
        return True
    observed = column.dropna()
    return bool(len(observed) > 0 and observed.nunique() <= 2 and holds_integers(observed))


def json_value(value: Any) -> Any:
    """Return ``value`` with tuples as lists, mappings as dicts and NumPy scalars as Python ones.

    Non-finite floats become ``None``, so the result is valid JSON.

    Args:
        value: A setting or result value.

    Returns:
        The JSON-ready value.
    """
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not isfinite(value):
        return None
    return value
