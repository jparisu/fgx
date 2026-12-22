"""Package-private helpers of :mod:`fgx.explaining`, shared by its submodules.

- option validation: backends, band modes, grid sizes, bandwidth factors, the
  periods, smoothings and localities of the default contexts, class selectors;
- categories: category positions ``0 .. gamma - 1`` on the x axis, and their
  tick texts;
- contexts and data: the default context of a feature, the reference
  DataFrame, and what a context studies (its feature, kind and categories).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral, Real
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from pandas import CategoricalDtype, DataFrame, Series
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring._shared import column_label
from fgx.coring.configuring.basing import BaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    FeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
from fgx.coring.configuring.localiting.LocalityConfiguration import KernelFactory
from fgx.explaining.summarizing import FeatureKind
from fgx.explaining.summarizing._shared import default_class
from fgx.mathing.localiting import Locality

_T = TypeVar("_T")

BACKENDS = ("matplotlib", "plotly")
"""Supported rendering backends."""


BAND_MODES = ("std", "minmax")
"""Band modes of :meth:`ExplanationSummary1D.band`."""


LocalityOverrides = tuple[dict[str, Locality], dict[str, dict[str, Locality]]]
"""``(localities for every feature, localities per feature)`` by locality name."""


# ----------------------------------------------------------------------
# Option validation
# ----------------------------------------------------------------------


def validate_choice(name: str, value: object, choices: Sequence[str]) -> str:
    """Return ``value`` when it is one of ``choices``.

    Args:
        name: Option name, used in the error message.
        value: The given value.
        choices: The accepted values.

    Returns:
        The value.

    Raises:
        ValueError: If ``value`` is not one of ``choices``.
    """
    if not isinstance(value, str) or value not in choices:
        options = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"{name} must be one of {options}, got {value!r}")
    return value


def validate_grid_size(grid_size: object) -> int | None:
    """Return the number of numerical grid points.

    Args:
        grid_size: Requested number of evenly spaced grid values, or ``None``
            for the library default.

    Returns:
        The number as an ``int``, or ``None``.

    Raises:
        TypeError: If ``grid_size`` is not an integer (booleans included).
        ValueError: If ``grid_size`` is smaller than ``2``.
    """
    if grid_size is None:
        return None
    if isinstance(grid_size, bool) or not isinstance(grid_size, Integral):
        raise TypeError(f"grid_size must be an integer, got {grid_size!r}")
    if int(grid_size) < 2:
        raise ValueError(f"grid_size must be at least 2, got {grid_size!r}")
    return int(grid_size)


def validate_bandwidth_factor(bandwidth_factor: object) -> float:
    """Return the factor applied to the Silverman widths of the l-PDP kernel.

    Args:
        bandwidth_factor: Requested factor.

    Returns:
        The factor as a ``float``.

    Raises:
        TypeError: If ``bandwidth_factor`` is not a real number (booleans
            included).
        ValueError: If ``bandwidth_factor`` is not positive and finite.
    """
    if isinstance(bandwidth_factor, bool) or not isinstance(bandwidth_factor, Real):
        raise TypeError(f"bandwidth_factor must be a real number, got {bandwidth_factor!r}")
    value = float(bandwidth_factor)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"bandwidth_factor must be positive and finite, got {value}")
    return value


def resolve_cyclic_features(cyclic_features: Mapping[str, float] | None) -> dict[str, float]:
    """Return the period of every cyclic feature.

    Args:
        cyclic_features: Mapping of feature name to its period ``P``.

    Returns:
        The periods as floats.

    Raises:
        TypeError: If ``cyclic_features`` is not a mapping or a period is not a
            real number (booleans included).
        ValueError: If a period is not positive and finite.
    """
    if cyclic_features is None:
        return {}
    if not isinstance(cyclic_features, Mapping):
        raise TypeError("cyclic_features must map feature names to periods")
    periods: dict[str, float] = {}
    for feature, period in cyclic_features.items():
        if isinstance(period, bool) or not isinstance(period, Real):
            raise TypeError(f"cyclic_features[{feature!r}] must be a real number, got {period!r}")
        value = float(period)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"cyclic_features[{feature!r}] must be positive and finite")
        periods[feature] = value
    return periods


def resolve_categorical_smoothing(
    smoothing: float | Mapping[str, float] | None,
) -> tuple[float | None, dict[str, float]]:
    """Return the Aitchison-Aitken smoothing for every and for single features.

    Args:
        smoothing: ``lambda`` of paper Eq. (10) for every categorical feature
            (a number), per feature (a mapping), or ``None`` for the library
            default.

    Returns:
        ``(lambda for every feature or None, lambda per feature)``.

    Raises:
        TypeError: If a value is not a real number (booleans included).
        ValueError: If a value is not in ``[0, 1]``. The exact upper bound,
            ``(gamma - 1) / gamma``, is checked when the feature is configured.
    """
    if smoothing is None:
        return None, {}
    if isinstance(smoothing, Mapping):
        return None, {
            feature: _smoothing_value(value, f"categorical_smoothing[{feature!r}]")
            for feature, value in smoothing.items()
        }
    return _smoothing_value(smoothing, "categorical_smoothing"), {}


def _smoothing_value(value: object, name: str) -> float:
    """Return a smoothing ``lambda`` in ``[0, 1]`` as a float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not np.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{name} must be in [0, (gamma - 1) / gamma], got {number}")
    return number


def resolve_localities(
    localities: Mapping[str, Locality | Mapping[str, Locality]] | None,
) -> LocalityOverrides:
    """Split the ``localities`` option into shared and per-feature overrides.

    A value that is a :class:`Locality` is registered under its key for every
    feature; a value that is a mapping holds the localities of the feature
    named by its key.

    Args:
        localities: ``{name: Locality}`` and/or ``{feature: {name: Locality}}``.

    Returns:
        ``(localities for every feature, localities per feature)``.

    Raises:
        TypeError: If a key is not a string or a value is neither a
            :class:`Locality` nor a mapping of names to localities.
        ValueError: If a locality of known dimension is not one-dimensional.
    """
    if localities is None:
        return {}, {}
    if not isinstance(localities, Mapping):
        raise TypeError("localities must be a mapping")
    shared: dict[str, Locality] = {}
    per_feature: dict[str, dict[str, Locality]] = {}
    for key, value in localities.items():
        if not isinstance(key, str):
            raise TypeError(f"localities keys must be strings, got {key!r}")
        if isinstance(value, Locality):
            shared[key] = _one_dimensional(value, f"localities[{key!r}]")
        elif isinstance(value, Mapping):
            per_feature[key] = _feature_localities(key, value)
        else:
            raise TypeError(
                f"localities[{key!r}] must be a Locality or a mapping of names to localities"
            )
    return shared, per_feature


def _feature_localities(feature: str, localities: Mapping[Any, Any]) -> dict[str, Locality]:
    """Return the validated localities of one feature."""
    resolved: dict[str, Locality] = {}
    for name, locality in localities.items():
        label = f"localities[{feature!r}][{name!r}]"
        if not isinstance(name, str) or not isinstance(locality, Locality):
            raise TypeError(f"{label} must map a locality name to a Locality")
        resolved[name] = _one_dimensional(locality, label)
    return resolved


def _one_dimensional(locality: Locality, label: str) -> Locality:
    """Return ``locality`` when it is (or may be) defined over one dimension."""
    dimension = locality.dimension
    if dimension is not None and dimension != 1:
        raise ValueError(
            f"{label} is defined over {dimension} dimensions; every cell explains one "
            "feature, so localities must be one-dimensional"
        )
    return locality


def resolve_index(index: int, size: int, name: str) -> int:
    """Return ``index`` in ``[0, size)``, counting negative values from the end.

    Args:
        index: The index.
        size: Number of entries.
        name: Option name, used in the error message.

    Returns:
        The non-negative index.

    Raises:
        ValueError: If ``index`` is out of range.
    """
    if not -size <= index < size:
        raise ValueError(f"{name} index {index} is out of range for {size} entries")
    return index % size


def validate_class_selector(selector: object, classes: Sequence[str]) -> None:
    """Raise when ``selector`` does not name one of ``classes``.

    Args:
        selector: Class name, class position (negative ones count from the
            end), or ``None`` (the default class: the second of two, the
            first otherwise).
        classes: The model's class names.

    Raises:
        TypeError: If ``selector`` is neither ``None``, a string nor an integer.
        ValueError: If ``selector`` names no class.
    """
    if selector is None:
        return
    if isinstance(selector, bool) or not isinstance(selector, str | Integral):
        raise TypeError(f"class_selector must be a class name or position, got {selector!r}")
    if isinstance(selector, Integral):
        resolve_index(int(selector), len(classes), "class_selector")
    elif selector not in classes:
        raise ValueError(f"class_selector {selector!r} is not a class; classes: {list(classes)}")


def class_key(keys: Sequence[str], selector: str | int | None) -> str:
    """Return the class key that ``selector`` designates among ``keys``.

    It resolves a selector exactly as :meth:`FGXplanation.for_class` does, so
    the raw points and the curves of a cell always show the same class.

    Args:
        keys: Class names in model output order.
        selector: Class name, class position, or ``None`` (the default class:
            the second of two, the first otherwise).

    Returns:
        The selected class name.

    Raises:
        TypeError: If ``selector`` is neither ``None``, a string nor an integer.
        ValueError: If ``selector`` names no class.
    """
    validate_class_selector(selector, keys)
    if selector is None:
        return default_class(list(keys))
    if isinstance(selector, str):
        return selector
    return keys[int(selector)]


# ----------------------------------------------------------------------
# Categories
# ----------------------------------------------------------------------


def is_categorical_column(column: Series) -> bool:
    """Return whether a dataset column holds categories rather than numbers.

    String, object, ``category`` and boolean columns are categorical; every
    other numeric column is numerical.

    Args:
        column: A dataset column.

    Returns:
        ``True`` for a categorical column.
    """
    dtype = column.dtype
    if isinstance(dtype, CategoricalDtype) or is_bool_dtype(dtype):
        return True
    return not is_numeric_dtype(dtype)


def category_positions(values: ArrayLike, categories: Sequence[Any]) -> np.ndarray:
    """Return the x position of every value: the index of its category.

    Args:
        values: Category values (one per instance).
        categories: The ordered categories, drawn at ``0 .. gamma - 1``.

    Returns:
        Float array of positions; NaN for a value that is not a category.
    """
    index = pd.Index(list(categories), dtype=object)
    codes = np.asarray(index.get_indexer(np.asarray(values, dtype=object).reshape(-1)))
    positions = np.asarray(codes, dtype=float)
    positions[codes < 0] = np.nan
    return positions


def category_label(value: object) -> str:
    """Return the tick text of a category.

    Integral floats drop their ``.0`` (a category encoded ``2.0`` reads ``2``).

    Args:
        value: A category.

    Returns:
        Its text.
    """
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def bar_edges(count: int, bar_width: float) -> list[float]:
    """Return histogram edges centering one bar of ``bar_width`` on each position.

    The edges alternate a bar bin around each integer position ``0 .. count -
    1`` with an empty gap bin, so adjacent bars render separated.

    Args:
        count: Number of categories.
        bar_width: Relative bar width in ``(0, 1]``.

    Returns:
        The bin edges.
    """
    half = 0.5 * bar_width
    edges = [-half]
    for position in range(count):
        edges.append(position + half)
        if position < count - 1:
            edges.append(position + 1 - half)
    return edges


# ----------------------------------------------------------------------
# Contexts and data
# ----------------------------------------------------------------------


def keys_as_names(option: _T) -> _T:
    """Return a per-feature mapping with every key as its string name.

    A column label such as the ``0`` of ``DataFrame(array)`` becomes ``"0"``,
    the name :func:`normalize_features` gives it. A value that is not a
    mapping is returned unchanged, for its resolver to check.

    Args:
        option: A per-feature option such as ``cyclic_features``.

    Returns:
        The option with string keys.
    """
    if isinstance(option, Mapping):
        return cast(_T, {str(key): value for key, value in option.items()})
    return option


def dataset_columns(bases: Iterable[BaseConfiguration]) -> list[str]:
    """Return the feature names of every dataset, each once, in order of appearance.

    Args:
        bases: The base configurations of the datasets.

    Returns:
        The column names.
    """
    columns: dict[str, None] = {}
    for base in bases:
        columns.update(dict.fromkeys(base.features()))
    return list(columns)


def check_feature_names(option: str, names: Iterable[str], columns: Sequence[str]) -> None:
    """Raise an error when an option names a feature that is not a dataset column.

    A per-feature option may name a column that the figure does not study, so
    one option can serve several figures; a name that is no column at all is
    a typo, and the option would be silently ignored.

    Args:
        option: Name of the option, for the message.
        names: The feature names the option holds.
        columns: The columns of the datasets.

    Raises:
        ValueError: If a name is not in ``columns``.
    """
    unknown = sorted(str(name) for name in names if name not in columns)
    if unknown:
        raise ValueError(
            f"{option} names {unknown}, which are not columns of the dataset; "
            f"columns: {list(columns)}"
        )


def normalize_features(features: object, *, allow_empty: bool = False) -> list[str]:
    """Return feature names as a list of strings.

    A single name is wrapped in a list. A non-string column label, such as the
    ``0`` of ``DataFrame(array)``, becomes its string name ``"0"`` (the name of
    :meth:`BaseConfiguration.features`).

    Args:
        features: One feature name or label, a sequence of them, or ``None``
            for no feature.
        allow_empty: Return an empty list when there is no feature instead of
            raising.

    Returns:
        The feature names.

    Raises:
        ValueError: If there is no feature and ``allow_empty`` is false.
    """
    if features is None:
        names: list[str] = []
    elif isinstance(features, str) or not isinstance(features, Iterable):
        names = [str(features)]
    else:
        names = [str(feature) for feature in features]
    if not names and not allow_empty:
        raise ValueError("features is empty; give at least one feature")
    return names


def dataframe_of(base: Any) -> DataFrame:
    """Return the reference dataset of a base configuration as a DataFrame.

    Args:
        base: A :class:`BaseConfiguration`.

    Returns:
        The dataset itself when it is a DataFrame (not a copy), otherwise the
        array wrapped with the configuration's feature names.
    """
    dataset = base.dataset
    if isinstance(dataset, DataFrame):
        return dataset
    array = np.asarray(dataset)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return DataFrame(array, columns=base.features())


def feature_column(dataframe: DataFrame, feature: str) -> Series:
    """Return the column of ``feature`` in a reference dataset.

    The column is found by its string name, so ``"0"`` names the column ``0``
    of ``DataFrame(array)``.

    Args:
        dataframe: Reference dataset.
        feature: Feature name.

    Returns:
        The feature column.

    Raises:
        KeyError: If no column is named ``feature``.
        ValueError: If several columns are named ``feature``.
    """
    column = dataframe[column_label(dataframe, feature)]
    if isinstance(column, DataFrame):
        raise ValueError(f"feature {feature!r} names more than one dataset column")
    return column


def build_feature_configuration(
    dataframe: DataFrame,
    feature: str,
    categorical: bool,
    grid_size: int | None = None,
) -> FeatureConfiguration:
    """Return the default configuration of a feature given by name.

    A categorical feature studies its observed categories
    (:meth:`CategoricalFeatureConfiguration.from_default`); a numerical one an
    evenly spaced grid over its observed range
    (:meth:`NumericalFeatureConfiguration.from_default`).

    Args:
        dataframe: Reference dataset.
        feature: Feature name.
        categorical: Whether the feature is categorical.
        grid_size: Number of numerical grid values (library default if ``None``).

    Returns:
        The feature configuration.

    Raises:
        ValueError: If the column is missing, has NaN values, or does not suit
            the configuration (e.g. a non-numeric column studied as numerical).
    """
    if categorical:
        return CategoricalFeatureConfiguration.from_default(dataframe, feature)
    return NumericalFeatureConfiguration.from_default(dataframe, feature, grid_size=grid_size)


def finite_max(values: ArrayLike) -> float:
    """Return the largest finite value, or ``0.0`` when there is none.

    Args:
        values: Numbers (NaN and infinities are ignored).

    Returns:
        The largest finite value.
    """
    array = np.asarray(values, dtype=float).reshape(-1)
    finite = array[np.isfinite(array)]
    return float(finite.max()) if finite.size else 0.0


def study_feature(context: ExplanationContext) -> str:
    """Return the one feature an explanation context studies.

    Args:
        context: The explanation context.

    Returns:
        The name of its study feature.

    Raises:
        TypeError: If ``context`` is not an :class:`ExplanationContext`.
        ValueError: If the context does not study exactly one feature.
    """
    if not isinstance(context, ExplanationContext):
        raise TypeError(f"context must be an ExplanationContext, got {type(context).__name__}")
    studied = context.configuration.study_features()
    if len(studied) != 1:
        raise ValueError(f"the context must study exactly one feature, it studies {studied}")
    return str(studied[0])


def feature_configuration(context: ExplanationContext) -> FeatureConfiguration:
    """Return the configuration (grid values) of the feature a context studies.

    Args:
        context: An explanation context studying one feature.

    Returns:
        The feature configuration.
    """
    return context.configuration.feature_configurations[0]


def feature_kind(context: ExplanationContext) -> FeatureKind:
    """Return whether the feature a context studies is drawn as numerical or categorical.

    Args:
        context: An explanation context studying one feature.

    Returns:
        :attr:`FeatureKind.CATEGORICAL` for a categorical configuration,
        :attr:`FeatureKind.NUMERICAL` otherwise.
    """
    if isinstance(feature_configuration(context), CategoricalFeatureConfiguration):
        return FeatureKind.CATEGORICAL
    return FeatureKind.NUMERICAL


def categories(context: ExplanationContext) -> list[Any]:
    """Return the ordered categories (grid values) of the feature a context studies.

    Args:
        context: An explanation context studying one feature.

    Returns:
        The grid values, drawn at positions ``0 .. gamma - 1``.
    """
    return list(feature_configuration(context).feature_values)


def category_ticks(context: ExplanationContext) -> dict[float, str] | None:
    """Return the x ticks of a categorical feature: its category names at ``0 .. gamma - 1``.

    Args:
        context: An explanation context studying one feature.

    Returns:
        The tick texts by position, or ``None`` for a numerical feature.
    """
    if feature_kind(context) is not FeatureKind.CATEGORICAL:
        return None
    return {float(index): category_label(value) for index, value in enumerate(categories(context))}


def class_names(context: ExplanationContext) -> list[str]:
    """Return the class names of the model of a context (empty for regression).

    Args:
        context: An explanation context.

    Returns:
        The class names, or an empty list when the model has one output.
    """
    classes = context.configuration.base_configuration.classes()
    return list(classes) if len(classes) > 1 else []


def base_dataframe(context: ExplanationContext) -> DataFrame:
    """Return the reference dataset of a context as a DataFrame.

    Args:
        context: An explanation context.

    Returns:
        The reference dataset.
    """
    return dataframe_of(context.configuration.base_configuration)


def default_context(
    base: BaseConfiguration,
    name: str,
    configuration: FeatureConfiguration | None = None,
    *,
    categorical: bool | None = None,
    period: float | None = None,
    smoothing: float | None = None,
    grid_size: int | None = None,
    kernel: KernelFactory | None = None,
    bandwidth_factor: float = 1.0,
    localities: Mapping[str, Locality] | None = None,
) -> ExplanationContext:
    """Return the default explanation context of one feature.

    The context studies ``name`` with ``configuration``, or with its default
    configuration: the observed categories of a categorical feature
    (``categorical``, or a string / object / ``category`` / boolean column) and
    the default grid of a numerical one
    (:meth:`NumericalFeatureConfiguration.from_default` with ``grid_size``).
    Its localities are the three defaults of :func:`default_localities`
    (with ``kernel``, ``bandwidth_factor``, the cyclic ``period`` and the
    categorical ``smoothing``), then ``localities``, which replace them or add
    new names.

    Args:
        base: The model and its reference dataset.
        name: The feature name.
        configuration: The feature configuration, or ``None`` for the default.
        categorical: ``True`` to study the observed categories of a numerically
            encoded feature; ``None`` decides from the column type.
        period: Period of a cyclic numerical feature, or ``None``.
        smoothing: Aitchison-Aitken ``lambda`` of a categorical feature, or
            ``None`` for the library default.
        grid_size: Number of grid values of a numerical feature, or ``None``
            for the default grid.
        kernel: Kernel of the ``"kernel"`` locality of a numerical feature;
            the library default when ``None``.
        bandwidth_factor: Factor applied to the Silverman width of that kernel.
        localities: One-dimensional localities by name.

    Returns:
        The explanation context, studying only ``name``.

    Raises:
        ValueError: If ``name`` is not a feature of the dataset, a categorical
            feature has a period, or the column does not suit its
            configuration.

    Warns:
        UserWarning: If the column holds dates, which are studied as
            categories.
    """
    available = base.features()
    if name not in available:
        raise ValueError(f"feature {name!r} is not in the dataset; features: {available}")
    dataframe = dataframe_of(base)
    if configuration is None:
        if categorical is None:
            column = feature_column(dataframe, name)
            categorical = is_categorical_column(column)
            _warn_about_dates(name, column)
        configuration = build_feature_configuration(
            dataframe, name, categorical=categorical, grid_size=grid_size
        )
    is_categorical = isinstance(configuration, CategoricalFeatureConfiguration)
    if is_categorical and period is not None:
        raise ValueError(f"feature {name!r} is categorical and cannot be in cyclic_features")
    options: dict[str, Any] = {"bandwidth_factor": bandwidth_factor}
    if kernel is not None:
        options["kernel"] = kernel
    localities_of = default_localities(
        dataframe,
        [configuration],
        periods={name: period} if period is not None else None,
        smoothing=smoothing if is_categorical else None,
        **options,
    )
    for locality_name, locality in (localities or {}).items():
        localities_of[locality_name] = LocalityConfiguration([name], locality)
    return ExplanationContext(ExplanationConfiguration(base, [configuration], localities_of))


def _warn_about_dates(name: str, column: Series) -> None:
    """Warn that a date column is studied as categories, one per date."""
    if is_datetime64_any_dtype(column.dtype):
        warnings.warn(
            f"Feature {name!r} holds dates, so it is studied as {column.nunique()} categories; "
            "convert it to a number (e.g. days since the first date) to study it as numerical.",
            UserWarning,
            stacklevel=4,
        )
