"""Run the whole workflow of the command line and the web app: data, model, figure."""

from __future__ import annotations

import re
import time
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import PurePath
from typing import Any

import numpy as np
from pandas import DataFrame

from fgx._applying._code_writing import application_code
from fgx._applying._shared import (
    AUTO_FEATURES,
    CATEGORICAL_ONLY_TECHNIQUES,
    DEFAULT_TABLE_NAME,
    KERNEL_TECHNIQUES,
    KERNELS,
    MAX_CLASSES,
    MAX_EXPLAINED_CATEGORIES,
    MEDIA_TYPES,
    ONE_CLASS_TECHNIQUES,
    PAPER_FEATURES,
    RunPlan,
    TablePlan,
    builder_options,
    bundled_takes_rng,
    check_techniques,
    default_techniques,
    export_options,
    guess_problem_type,
    holds_integers,
    infer_column_types,
    is_text_column,
    load_bundled,
    pipeline_options,
    plot_options,
)
from fgx._applying.ApplicationConfiguration import ApplicationConfiguration
from fgx._applying.ApplicationResult import ApplicationResult
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.configuring.localiting import LocalityConfiguration
from fgx.datasetting import (
    ClassificationDatasetAsset,
    DatasetAsset,
    DatasetMetadata,
    DatasetPipeline,
    RegressionDatasetAsset,
    SklearnModelBuilder,
    dataset_metadata,
)
from fgx.datasetting.modeling import default_hyperparameters
from fgx.explaining.gridding import ExplanationGridPlot
from fgx.explaining.summarizing._shared import default_class
from fgx.mathing.randoming import RandomGenerator

_RESERVED_PARAMETERS = frozenset({"rng", "prediction_method", "categorical_features"})
_IGNORED_WARNINGS = (DeprecationWarning, PendingDeprecationWarning, FutureWarning)
_MAX_WARNING_LENGTH = 300


def run_application(
    configuration: ApplicationConfiguration,
    table: DataFrame | None = None,
    *,
    table_path: str = DEFAULT_TABLE_NAME,
    figure_path: str | None = None,
) -> ApplicationResult:
    """Train a model, explain it and draw the figure, as the CLI and the web app do.

    The steps, all seeded by ``configuration.seed`` through one
    :class:`~fgx.mathing.randoming.RandomGenerator`:

    1. Load the bundled dataset, or take ``table`` (column labels become
       text, so ``pd.DataFrame(array)`` gives columns ``"0"``, ``"1"``, ...);
       drop ``drop_columns`` and the rows without a target; resolve the task
       and the column types.
    2. Keep a random sample of ``max_rows`` rows.
    3. Fit the model preset with :class:`~fgx.datasetting.DatasetPipeline`
       (train/test split, missing values) and score it on the test rows.
    4. Keep a random sample of ``explain_rows`` of the explained rows.
    5. Choose up to three features when none is given: the ones whose shuffling
       changes the predictions most.
    6. Draw :class:`~fgx.explaining.ExplanationGridPlot` and encode it.

    The result carries a Python script that repeats these steps.

    Args:
        configuration: The settings of the run.
        table: A table to explain instead of a bundled dataset (then
            ``configuration.dataset`` must be ``None`` and
            ``configuration.target`` set), for example from
            :func:`~fgx._applying.read_table`.
        table_path: Path of the table file, which the script reads.
        figure_path: Path of the figure the script writes; by default
            ``fgx-<data>-<target>-<model>.<format>``.

    Returns:
        The figure, the model score, notes for the user and the script.

    Raises:
        TypeError: If ``configuration`` or ``table`` has the wrong type.
        ValueError: If a setting does not fit the data (unknown column, wrong
            task, too many categories, ...) or the model rejects it.
        ImportError: If the HTML format is requested without plotly.
    """
    if not isinstance(configuration, ApplicationConfiguration):
        raise TypeError("configuration must be an ApplicationConfiguration")
    if table is not None and not isinstance(table, DataFrame):
        raise TypeError(f"table must be a pandas DataFrame, got {type(table).__name__}")
    start = time.perf_counter()
    notes: list[str] = []
    rng = RandomGenerator(configuration.seed)
    frame, table_plan = _prepare_table(configuration, table, rng, notes, table_path)
    pipeline, model_parameters = _fit_model(configuration, frame, table_plan, rng, notes)
    base, explain_rows = _explained_base(configuration, table_plan, pipeline, rng, notes)
    plan = _plan_explanation(
        configuration, table_plan, base, rng, notes, model_parameters, explain_rows, figure_path
    )
    notes += _class_notes(plan, base)
    image = _draw(plan, base, notes)
    notes += _lpdp_gap_notes(plan, base)
    return _result(plan, pipeline, base, image, notes, time.perf_counter() - start)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------


def _prepare_table(
    configuration: ApplicationConfiguration,
    table: DataFrame | None,
    rng: RandomGenerator,
    notes: list[str],
    table_path: str,
) -> tuple[DataFrame, TablePlan]:
    """Return the table to fit on and the data steps that produced it."""
    frame, asset = _source(configuration, table, rng)
    metadata = None if asset is None else asset.metadata()
    target = _target(configuration, frame, metadata)
    frame = _drop_columns(frame, configuration.drop_columns, target)
    frame, drops_missing_target = _drop_missing_target(frame, target, notes)
    problem_type = _problem_type(configuration.task, frame, target, metadata)
    features = frame.drop(columns=[target])
    _check_empty_columns(features)
    categorical, cyclic = _column_types(configuration, features, metadata)
    _check_features(configuration.features, list(features.columns), target)
    frame, sample_rows = _sample_rows(frame, configuration.max_rows, rng, notes)
    frame, integer_target = _integer_target(frame, target, problem_type)
    plan = TablePlan(
        dataset=configuration.dataset,
        dataset_takes_rng=configuration.dataset is not None
        and bundled_takes_rng(configuration.dataset),
        table_path=table_path,
        drop_columns=configuration.drop_columns,
        target=target,
        drops_missing_target=drops_missing_target,
        sample_rows=sample_rows,
        integer_target=integer_target,
        problem_type=problem_type,
        dataset_name=_dataset_name(configuration, table_path),
        class_names=_class_names(asset, metadata, target),
        categorical_columns=tuple(categorical),
        numeric_categorical=tuple(name for name in categorical if not is_text_column(frame[name])),
        cyclic_columns=cyclic,
        credit="" if metadata is None else metadata.credit(),
    )
    return frame, plan


def _source(
    configuration: ApplicationConfiguration, table: DataFrame | None, rng: RandomGenerator
) -> tuple[DataFrame, DatasetAsset | None]:
    """Return the full table, with the bundled asset it comes from (``None`` for a table)."""
    if table is not None:
        if configuration.dataset is not None:
            raise ValueError(
                "Give either a bundled dataset or a table, not both: set dataset to null "
                "to explain the table"
            )
        if configuration.target is None:
            raise ValueError("Choose the target column of the table")
        return _with_text_labels(table), None
    if configuration.dataset is None:
        raise ValueError("Choose a bundled dataset or give a table")
    asset = load_bundled(configuration.dataset, rng)
    return asset.full_dataframe(), asset


def _with_text_labels(table: DataFrame) -> DataFrame:
    """Return a copy of the table whose column labels are text (``0`` becomes ``"0"``).

    Raises:
        ValueError: If two labels have the same text, such as ``0`` and ``"0"``.
    """
    names = [str(label) for label in table.columns]
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        raise ValueError(f"The table has several columns named {_names(repeated)}")
    frame = table.copy()
    frame.columns = names
    return frame


def _target(
    configuration: ApplicationConfiguration, frame: DataFrame, metadata: DatasetMetadata | None
) -> str:
    """Return the target column."""
    target = configuration.target
    if target is None:
        assert metadata is not None  # a table always comes with a target
        target = metadata.target
    if target not in frame.columns:
        raise ValueError(f"Unknown target {target!r}; the columns are {_names(frame.columns)}")
    return target


def _drop_columns(frame: DataFrame, columns: Sequence[str], target: str) -> DataFrame:
    """Return the table without ``columns``."""
    unknown = [name for name in columns if name not in frame.columns]
    if unknown:
        raise ValueError(f"Cannot drop unknown column(s) {unknown}")
    if target in columns:
        raise ValueError(f"The target {target!r} cannot be dropped")
    if frame.shape[1] - len(columns) < 2:
        raise ValueError("Keep at least one column besides the target")
    return frame.drop(columns=list(columns))


def _drop_missing_target(frame: DataFrame, target: str, notes: list[str]) -> tuple[DataFrame, bool]:
    """Return the rows that have a target value, and whether rows were removed."""
    missing = int(frame[target].isna().sum())
    if missing == 0:
        return frame, False
    frame = frame.dropna(subset=[target]).reset_index(drop=True)
    if len(frame) < 2:
        raise ValueError(f"Fewer than two rows have a value of the target {target!r}")
    notes.append(f"Removed {_count(missing, 'row')} without a value of the target {target!r}.")
    return frame, True


def _problem_type(
    task: str, frame: DataFrame, target: str, metadata: DatasetMetadata | None
) -> str:
    """Return the task: the given one, or the one the target calls for."""
    column = frame[target]
    if task == "auto":
        if metadata is not None and metadata.target == target:
            task = metadata.task
        else:
            task = guess_problem_type(column)
    if task == "regression" and is_text_column(column):
        raise ValueError(f"The target {target!r} holds text, so the task must be classification")
    if task == "classification":
        classes = int(column.nunique(dropna=True))
        if classes < 2:
            raise ValueError(f"The target {target!r} has a single class")
        if classes > MAX_CLASSES:
            raise ValueError(
                f"The target {target!r} has {classes} distinct values, too many classes "
                f"(at most {MAX_CLASSES}); use regression"
            )
    return task


def _column_types(
    configuration: ApplicationConfiguration,
    features: DataFrame,
    metadata: DatasetMetadata | None,
) -> tuple[list[str], dict[str, float]]:
    """Return the categorical feature columns and the period of the cyclic ones.

    Given ``categorical_features`` and ``cyclic_features`` are the complete
    specification (text columns are always categorical); omitted ones come from
    the metadata or the column values.
    """
    names = [str(column) for column in features.columns]
    text = {name for name in names if is_text_column(features[name])}
    inferred_categorical, inferred_cyclic = infer_column_types(features, metadata)
    if configuration.cyclic_features is None:
        cyclic = dict(inferred_cyclic)
    else:
        _check_known(configuration.cyclic_features, names, "cyclic_features")
        texts = sorted(text & set(configuration.cyclic_features))
        if texts:
            raise ValueError(f"{texts} hold text, so they cannot be cyclic")
        cyclic = dict(configuration.cyclic_features)
    if configuration.categorical_features is None:
        categorical = set(inferred_categorical) - set(cyclic)
    else:
        _check_known(configuration.categorical_features, names, "categorical_features")
        categorical = set(configuration.categorical_features) | text
        cyclic = {name: period for name, period in cyclic.items() if name not in categorical}
    return [name for name in names if name in categorical], {
        name: cyclic[name] for name in names if name in cyclic
    }


def _check_empty_columns(features: DataFrame) -> None:
    """Raise when a feature column has no value at all."""
    empty = [str(name) for name in features.columns if features[name].isna().all()]
    if len(empty) == 1:
        raise ValueError(f"Column {empty[0]!r} has no value; remove that column")
    if empty:
        raise ValueError(f"Columns {_names(empty)} have no value; remove those columns")


def _check_known(columns: Iterable[str], names: list[str], setting: str) -> None:
    """Raise when a setting names a column that is not a feature column."""
    unknown = [column for column in columns if column not in names]
    if unknown:
        raise ValueError(f"{setting} names unknown column(s) {unknown}")


def _check_features(features: Sequence[str], names: list[str], target: str) -> None:
    """Raise when a feature to explain is not a feature column."""
    if target in features:
        raise ValueError(f"The target {target!r} cannot be explained")
    unknown = [feature for feature in features if feature not in names]
    if unknown:
        raise ValueError(f"Unknown feature(s) {unknown}; the feature columns are {names}")


def _sample_rows(
    frame: DataFrame, max_rows: int | None, rng: RandomGenerator, notes: list[str]
) -> tuple[DataFrame, int | None]:
    """Return a random sample of ``max_rows`` rows in their order, and its size."""
    total = len(frame)
    if max_rows is None or total <= max_rows:
        return frame, None
    rows = np.sort(rng.permutation(total)[:max_rows])
    notes.append(f"Used a random sample of {max_rows} of the {total} rows (max_rows).")
    return frame.iloc[rows].reset_index(drop=True), max_rows


def _integer_target(frame: DataFrame, target: str, problem_type: str) -> tuple[DataFrame, bool]:
    """Return the table with whole-number float class labels cast to integers."""
    column = frame[target]
    if problem_type != "classification" or is_text_column(column):
        return frame, False
    if column.dtype.kind != "f" or not holds_integers(column):
        return frame, False
    frame = frame.copy()
    frame[target] = column.astype("int64")
    return frame, True


def _dataset_name(configuration: ApplicationConfiguration, table_path: str) -> str:
    """Return the name of the dataset asset: the bundled name or the file stem."""
    if configuration.dataset is not None:
        return configuration.dataset
    return PurePath(table_path).stem or "data"


def _class_names(
    asset: DatasetAsset | None, metadata: DatasetMetadata | None, target: str
) -> tuple[str, ...] | None:
    """Return the class names of a bundled classification dataset with its default target."""
    if not isinstance(asset, ClassificationDatasetAsset) or metadata is None:
        return None
    names = asset.class_names()
    if metadata.target != target or not names:
        return None
    return tuple(names)


def _asset(frame: DataFrame, plan: TablePlan) -> DatasetAsset:
    """Return the dataset asset of the prepared table."""
    if plan.problem_type == "classification":
        names = None if plan.class_names is None else list(plan.class_names)
        return ClassificationDatasetAsset.from_dataframe(
            frame, plan.target, dataset_name=plan.dataset_name, class_names=names
        )
    return RegressionDatasetAsset.from_dataframe(frame, plan.target, dataset_name=plan.dataset_name)


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------


def _fit_model(
    configuration: ApplicationConfiguration,
    frame: DataFrame,
    table: TablePlan,
    rng: RandomGenerator,
    notes: list[str],
) -> tuple[DatasetPipeline, dict[str, Any]]:
    """Return the fitted pipeline and the hyperparameters given to the preset."""
    parameters = _model_parameters(configuration, table.problem_type)
    builder = SklearnModelBuilder.from_preset(
        configuration.model,
        table.problem_type,
        rng=rng,
        **builder_options(table, configuration.scale_numeric, parameters),
    )
    options = pipeline_options(configuration.test_size, configuration.missing)
    pipeline = DatasetPipeline(_asset(frame, table), builder, rng=rng, **options)
    notes += _missing_notes(frame.drop(columns=[table.target]), configuration.missing)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit()
    notes += _warning_notes(caught, keep_runtime=True)
    return pipeline, parameters


def _model_parameters(configuration: ApplicationConfiguration, problem_type: str) -> dict[str, Any]:
    """Return the hyperparameters, with lists as tuples where the preset uses tuples."""
    reserved = sorted(_RESERVED_PARAMETERS & set(configuration.model_parameters))
    if reserved:
        raise ValueError(f"{reserved} are not model hyperparameters")
    defaults = default_hyperparameters(configuration.model, problem_type)
    parameters: dict[str, Any] = {}
    for name, value in configuration.model_parameters.items():
        if isinstance(defaults.get(name), tuple) and isinstance(value, list):
            value = tuple(value)
        parameters[name] = value
    return parameters


def _missing_notes(features: DataFrame, missing: str) -> list[str]:
    """Return notes about the missing and infinite feature values, if there are any."""
    infinite = _infinite_values(features)
    absent = features.isna() | infinite
    counts = absent.sum()
    columns = [str(name) for name, count in counts.items() if count > 0]
    if not columns:
        return []
    notes = []
    infinite_counts = infinite.sum()
    if infinite_counts.sum() > 0:
        names = [str(name) for name, count in infinite_counts.items() if count > 0]
        total = int(infinite_counts.sum())
        notes.append(f"Treated {_count(total, 'infinite value')} in {_names(names)} as missing.")
    if missing == "drop":
        rows = int(absent.any(axis=1).sum())
        return [*notes, f"Removed {_count(rows, 'row')} with missing values in {_names(columns)}."]
    total = int(counts.sum())
    return [
        *notes,
        f"Filled {_count(total, 'missing value')} in {_names(columns)} with the training median "
        "(numbers) or most frequent value (text).",
    ]


def _infinite_values(features: DataFrame) -> DataFrame:
    """Return where a float feature value is infinite, which the pipeline treats as missing."""
    infinite = DataFrame(False, index=features.index, columns=features.columns)
    for name in features.columns:
        if features[name].dtype.kind == "f":
            infinite[name] = features[name].isin([np.inf, -np.inf])
    return infinite


def _warning_notes(caught: Iterable[warnings.WarningMessage], keep_runtime: bool) -> list[str]:
    """Return the distinct warnings worth showing to the user."""
    notes: list[str] = []
    for item in caught:
        category = item.category
        if issubclass(category, _IGNORED_WARNINGS):
            continue
        if issubclass(category, RuntimeWarning) and not keep_runtime:
            continue
        message = re.sub(r"\s+", " ", str(item.message)).strip()[:_MAX_WARNING_LENGTH]
        note = f"{category.__name__}: {message}"
        if note not in notes:
            notes.append(note)
    return notes


# ----------------------------------------------------------------------
# Explanations
# ----------------------------------------------------------------------


def _explained_base(
    configuration: ApplicationConfiguration,
    table: TablePlan,
    pipeline: DatasetPipeline,
    rng: RandomGenerator,
    notes: list[str],
) -> tuple[BaseConfiguration, int | None]:
    """Return the base configuration over the explained rows, and the sample size."""
    base = pipeline.base_configuration(configuration.explain_split)
    data = base.dataset
    assert isinstance(data, DataFrame)
    limit = configuration.explain_rows
    if limit is None or len(data) <= limit:
        return base, None
    rows = np.sort(rng.permutation(len(data))[:limit])
    sample = data.iloc[rows].reset_index(drop=True)
    notes.append(
        f"Explained a random sample of {limit} of the {len(data)} "
        f"{configuration.explain_split} rows (explain_rows)."
    )
    if table.problem_type == "classification":
        classes = base.classes()
        return (
            ClassificationBaseConfiguration(pipeline.predict_callable(), sample, classes),
            limit,
        )
    return RegressionBaseConfiguration(pipeline.predict_callable(), sample), limit


def _plan_explanation(
    configuration: ApplicationConfiguration,
    table: TablePlan,
    base: BaseConfiguration,
    rng: RandomGenerator,
    notes: list[str],
    model_parameters: dict[str, Any],
    explain_rows: int | None,
    figure_path: str | None,
) -> RunPlan:
    """Return the whole run plan once the explained rows are known."""
    data = base.dataset
    assert isinstance(data, DataFrame)
    only_categorical = _draws_only_categorical(configuration, table)
    features = (
        configuration.features
        or _paper_features(table, data, notes, only_categorical)
        or _choose_features(base, data, table, rng, notes, only_categorical)
    )
    _check_categories(features, table, data, configuration.categorical_smoothing)
    return RunPlan(
        seed=configuration.seed,
        table=table,
        model=configuration.model,
        scale_numeric=configuration.scale_numeric,
        model_parameters=model_parameters,
        test_size=configuration.test_size,
        missing=configuration.missing,
        explain_split=configuration.explain_split,
        explain_rows=explain_rows,
        features=tuple(features),
        techniques=_techniques(configuration, table, features),
        categorical_smoothing=configuration.categorical_smoothing,
        grid_size=configuration.grid_size,
        kernel=configuration.kernel,
        bandwidth_factor=configuration.bandwidth_factor,
        class_name=_class_name(configuration, table, base),
        distribution=configuration.distribution,
        width=configuration.width,
        height=configuration.height,
        format=configuration.format,
        dpi=configuration.dpi,
        figure_path=figure_path or _figure_name(configuration, table),
    )


def _draws_only_categorical(configuration: ApplicationConfiguration, table: TablePlan) -> bool:
    """Return whether a ticked technique draws categorical features only (violins, boxes)."""
    techniques = configuration.techniques or default_techniques(table.problem_type)
    return any(name in CATEGORICAL_ONLY_TECHNIQUES for name in techniques)


def _paper_features(
    table: TablePlan, data: DataFrame, notes: list[str], only_categorical: bool = False
) -> tuple[str, ...]:
    """Return the features the paper explains for a bundled dataset, or nothing.

    They apply to the dataset's default target when none of them was dropped,
    and, with ``only_categorical``, when they are all categorical.
    """
    if table.dataset is None or table.dataset not in PAPER_FEATURES:
        return ()
    features = PAPER_FEATURES[table.dataset]
    if dataset_metadata(table.dataset).target != table.target:
        return ()
    if not all(feature in data.columns for feature in features):
        return ()
    if only_categorical and any(name not in table.categorical_columns for name in features):
        return ()
    notes.append(
        f"No features chosen: explaining {', '.join(features)}, the features the paper "
        "explains for this dataset."
    )
    return features


def _choose_features(
    base: BaseConfiguration,
    data: DataFrame,
    table: TablePlan,
    rng: RandomGenerator,
    notes: list[str],
    only_categorical: bool = False,
) -> tuple[str, ...]:
    """Return up to three features whose shuffling changes the predictions most.

    With ``only_categorical`` (a ticked technique draws categorical features
    only) the candidates are the categorical features.
    """
    candidates = [
        str(name)
        for name in data.columns
        if _explainable(data[name], str(name) in table.categorical_columns)
        and (not only_categorical or str(name) in table.categorical_columns)
    ]
    if not candidates and only_categorical:
        raise ValueError(
            f"{sorted(CATEGORICAL_ONLY_TECHNIQUES)} only draw categorical features, and the "
            "data has no categorical feature to explain; tick another technique"
        )
    if not candidates:
        raise ValueError("No feature can be explained: every feature column is constant")
    changes = _prediction_changes(base, data, candidates, rng)
    order = sorted(range(len(candidates)), key=lambda index: -changes[index])
    chosen = tuple(candidates[index] for index in order[:AUTO_FEATURES])
    notes.append(
        f"No features chosen: explaining {', '.join(chosen)}, the ones whose shuffling "
        "changes the model's predictions most."
    )
    return chosen


def _explainable(column: Any, categorical: bool) -> bool:
    """Return whether a column varies and, if categorical, has few enough categories."""
    distinct = int(column.nunique(dropna=True))
    return distinct >= 2 and (not categorical or distinct <= MAX_EXPLAINED_CATEGORIES)


def _prediction_changes(
    base: BaseConfiguration, data: DataFrame, candidates: list[str], rng: RandomGenerator
) -> np.ndarray:
    """Return the mean absolute prediction change when each candidate column is shuffled.

    Every candidate is shuffled with the same permutation. The candidates are
    scored one at a time on a single working copy of the rows, so the memory
    stays proportional to the size of ``data`` however many columns it has.
    """
    permutation = rng.permutation(len(data))
    reference = _prediction_matrix(base, data)
    work = data.copy()
    changes = np.empty(len(candidates), dtype=float)
    for index, name in enumerate(candidates):
        work[name] = data[name].iloc[permutation].reset_index(drop=True)
        changes[index] = np.abs(_prediction_matrix(base, work) - reference).sum(axis=1).mean()
        work[name] = data[name]
    return changes


def _prediction_matrix(base: BaseConfiguration, data: DataFrame) -> np.ndarray:
    """Return the model output on ``data`` as an ``(n, outputs)`` float matrix."""
    return np.asarray(base.model(data), dtype=float).reshape(len(data), -1)


def _check_categories(
    features: Sequence[str], table: TablePlan, data: DataFrame, smoothing: float
) -> None:
    """Raise when an explained categorical feature has too many categories or too much smoothing."""
    for feature in features:
        if feature not in table.categorical_columns:
            continue
        gamma = int(data[feature].nunique(dropna=True))
        if gamma > MAX_EXPLAINED_CATEGORIES:
            raise ValueError(
                f"{feature!r} has {gamma} categories; at most {MAX_EXPLAINED_CATEGORIES} can be "
                "explained. Drop it or treat it as numerical"
            )
        bound = (gamma - 1) / gamma
        if gamma >= 2 and smoothing > bound:
            raise ValueError(
                f"categorical_smoothing {smoothing:g} is above (gamma - 1) / gamma = {bound:.4g} "
                f"for {feature!r}, which has {gamma} categories; use at most {bound:.4g}"
            )


def _techniques(
    configuration: ApplicationConfiguration, table: TablePlan, features: Sequence[str]
) -> tuple[str, ...]:
    """Return the techniques to draw, checked against the task and the feature types."""
    techniques = configuration.techniques or default_techniques(table.problem_type)
    check_techniques(techniques, table.problem_type)
    categorical_only = [name for name in techniques if name in CATEGORICAL_ONLY_TECHNIQUES]
    numerical = [name for name in features if name not in table.categorical_columns]
    if categorical_only and numerical:
        raise ValueError(
            f"{categorical_only} only draw categorical features, and {numerical} "
            f"{'is' if len(numerical) == 1 else 'are'} numerical"
        )
    return tuple(techniques)


def _class_name(
    configuration: ApplicationConfiguration, table: TablePlan, base: BaseConfiguration
) -> str | None:
    """Return the class drawn by the one-class techniques, checked against the model."""
    name = configuration.class_name
    if name is None:
        return None
    if table.problem_type != "classification":
        raise ValueError("class_name only applies to classification")
    classes = [str(value) for value in base.classes()]
    if name not in classes:
        raise ValueError(f"{name!r} is not a class of the model; the classes are {classes}")
    return name


def _class_notes(plan: RunPlan, base: BaseConfiguration) -> list[str]:
    """Return a note naming the class the one-class techniques draw, or saying none does."""
    if plan.table.problem_type != "classification":
        return []
    one_class = [name for name in plan.techniques if name in ONE_CLASS_TECHNIQUES]
    if one_class and plan.class_name is not None:
        return [f"Class drawn: {plan.class_name!r}."]
    if one_class:
        drawn = default_class([str(name) for name in base.classes()])
        return [f"Class drawn: {drawn!r} (the default class; choose another class to change it)."]
    if plan.class_name is not None:
        return [
            f"class_name {plan.class_name!r} is not used: {', '.join(plan.techniques)} draw "
            "every class. Add a one-class technique, such as PDP, to draw a single class."
        ]
    return []


def _figure_name(configuration: ApplicationConfiguration, table: TablePlan) -> str:
    """Return the default figure file name, ``fgx-<data>-<target>-<model>.<format>``."""
    parts = ["fgx", table.dataset_name, table.target, configuration.model]
    slugs = [re.sub(r"[^a-z0-9]+", "-", part.lower()).strip("-") or "data" for part in parts]
    return f"{'-'.join(slugs)}.{configuration.format}"


# ----------------------------------------------------------------------
# Figure and result
# ----------------------------------------------------------------------


def _draw(plan: RunPlan, base: BaseConfiguration, notes: list[str]) -> bytes:
    """Return the encoded figure; matplotlib figures opened here are closed."""
    import matplotlib.pyplot as plt

    open_figures = set(plt.get_fignums())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            plot = ExplanationGridPlot.from_default(base, list(plan.features), **plot_options(plan))
            image = plot.to_bytes(plan.format, **export_options(plan))
        finally:
            for number in set(plt.get_fignums()) - open_figures:
                plt.close(number)
    notes += _warning_notes(caught, keep_runtime=False)
    return image


def _lpdp_gap_notes(plan: RunPlan, base: BaseConfiguration) -> list[str]:
    """Return a note for each numerical feature whose l-PDP has gaps.

    A grid value where every kernel weight is zero (no explained row within a
    bounded kernel's reach) has no l-PDP.
    """
    if not KERNEL_TECHNIQUES & set(plan.techniques):
        return []
    data = base.dataset
    assert isinstance(data, DataFrame)
    notes = []
    for feature in plan.features:
        if feature in plan.table.categorical_columns:
            continue
        configuration = NumericalFeatureConfiguration.from_default(
            data, feature, grid_size=plan.grid_size
        )
        period = plan.explained_cyclic.get(feature)
        kernel = LocalityConfiguration.from_kernel(
            data,
            [configuration],
            kernel=KERNELS[plan.kernel],
            bandwidth_factor=plan.bandwidth_factor,
            periods=None if period is None else {feature: period},
        )
        explanation = ExplanationConfiguration(base, [configuration], {"kernel": kernel})
        weights = ExplanationContext(explanation).weights("kernel")
        totals = weights.reduce("dataset_index", "sum")
        size = totals.shape()[0]
        gaps = sum(1 for index in range(size) if not float(totals[index]) > 0.0)
        if gaps:
            notes.append(
                f"The l-PDP of {feature!r} is undefined at {gaps} of {size} grid values: no "
                f"explained row is within reach of the {plan.kernel} kernel there. A larger "
                "bandwidth_factor closes the gaps."
            )
    return notes


def _result(
    plan: RunPlan,
    pipeline: DatasetPipeline,
    base: BaseConfiguration,
    image: bytes,
    notes: list[str],
    elapsed: float,
) -> ApplicationResult:
    """Return the result of the run."""
    classification = plan.table.problem_type == "classification"
    n_train = len(pipeline.train_target())
    n_test = len(pipeline.test_target())
    return ApplicationResult(
        image=image,
        media_type=MEDIA_TYPES[plan.format],
        format=plan.format,
        problem_type=plan.table.problem_type,
        target=plan.table.target,
        features=plan.features,
        class_names=tuple(str(name) for name in base.classes()) if classification else (),
        model=plan.model,
        metric_name="accuracy" if classification else "R2",
        test_score=pipeline.test_score(),
        n_rows=n_train + n_test,
        n_train=n_train,
        n_test=n_test,
        credit=plan.table.credit,
        warnings=tuple(notes),
        elapsed_seconds=elapsed,
        python_code=application_code(plan),
    )


def _count(number: int, noun: str) -> str:
    """Return ``"1 row"`` or ``"3 rows"``."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _names(names: Iterable[Any]) -> str:
    """Return column names as readable text: ``'a', 'b' and 'c'``."""
    quoted = [repr(str(name)) for name in names]
    if len(quoted) <= 1:
        return "".join(quoted)
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"
