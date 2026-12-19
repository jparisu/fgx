"""Package-private helpers of :mod:`fgx.explaining`.

The helpers fall in four groups, shared by
:class:`~fgx.explaining.ExplanationGridPlot.ExplanationGridPlot`, the
distribution row and the 3D surface plot:

- text: LaTeX text-font commands rewritten into matplotlib mathtext for axis
  labels and tick texts;
- option validation: the checks behind the grid-plot constructor arguments;
- categories: observed category order, category positions ``0 .. gamma - 1``
  on the x axis, and their tick texts;
- contexts and data: per-feature feature configurations and explanation
  contexts, the reference DataFrame, and the class key of a selector;
- figure decorations: x ticks, a single legend, panel labels, column titles
  and a shared distribution-row y range, on either backend.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from pandas import CategoricalDtype, DataFrame, Series
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from fgx.coring import ExplanationContext
from fgx.coring.configuring._shared import column_label
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    FeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.summarizing import FeatureKind
from fgx.mathing.localiting import Locality
from fgx.mathing.localiting.kerneling import DegeneratedKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.utilizing.structuring import GenericRegistry
from fgx.visualizing.elementing.canvasing import Canvas, MatplotlibCanvas, PlotlyCanvas

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_T = TypeVar("_T")

DEFAULT_DATASET_LABEL = "dataset"
"""Dataset label of a single :class:`ExplanationContext` source."""

BACKENDS = ("matplotlib", "plotly")
"""Supported rendering backends."""

DIMENSION_KINDS = ("technique", "feature", "dataset")
"""Coordinate kinds that rows and columns may bind to."""

BAND_MODES = ("std", "minmax")
"""Band modes of :meth:`ExplanationSummary.band`."""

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

LocalityOverrides = tuple[dict[str, Locality], dict[str, dict[str, Locality]]]
"""``(localities for every feature, localities per feature)`` by locality name."""


@dataclass(frozen=True)
class RawData:
    """Per-instance data of one ``(dataset, feature)`` pair for the techniques.

    Attributes:
        x: Study-feature value of every instance (its category position for a
            categorical feature, NaN for a value that is not a category).
        y: Model response of every instance (the selected class probability for
            classification).
        classes: Predicted (argmax) class of every instance, or ``None`` for
            regression.
        feature: Original study-feature values, or ``None`` for regression.
        probabilities: Predicted probability of every class, keyed by class
            name, or ``None`` for regression.
    """

    x: np.ndarray
    y: np.ndarray
    classes: np.ndarray | None = None
    feature: np.ndarray | None = None
    probabilities: dict[str, np.ndarray] | None = None


# ----------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------


def resolve_axis_labels(labels: Mapping[str, str] | None) -> dict[str, str]:
    """Return the axis-label texts with their text-font commands rewritten.

    Args:
        labels: Mapping of row/column name to the text drawn in its place.

    Returns:
        The mapping with every text passed through :func:`latex_text_to_mathtext`.

    Raises:
        TypeError: If a text is not a string.
        ValueError: If a text has an unclosed text-font command.
    """
    if labels is None:
        return {}
    for name, text in labels.items():
        if not isinstance(text, str):
            raise TypeError(f"axis_labels[{name!r}] must be a string, got {type(text).__name__}")
    return {
        name: latex_text_to_mathtext(text, f"axis_labels[{name!r}]")
        for name, text in labels.items()
    }


def resolve_feature_ticks(
    ticks: Mapping[str, Mapping[float, str]] | None,
) -> dict[str, dict[float, str]]:
    """Return the per-feature x ticks with float positions and rewritten texts.

    Args:
        ticks: Mapping of feature name to a mapping of tick position to text.

    Returns:
        The validated ticks, positions as floats and texts passed through
        :func:`latex_text_to_mathtext`.

    Raises:
        TypeError: If an entry is not a mapping, a position is not a real
            number (booleans included), or a text is not a string.
        ValueError: If a text has an unclosed text-font command.
    """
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
            float(position): latex_text_to_mathtext(
                text, f"feature_ticks[{feature!r}][{position!r}]"
            )
            for position, text in feature_ticks.items()
        }
    return resolved


def latex_text_to_mathtext(text: str, name: str) -> str:
    r"""Rewrite LaTeX text-font commands (e.g. ``\texttt{...}``) into mathtext.

    Matplotlib mathtext has no ``\texttt`` / ``\textbf`` / ``\textit`` /
    ``\textrm`` / ``\textsf``, so each becomes its ``\math..`` font command:
    ``$\mathtt{...}$`` outside ``$...$`` and ``\mathtt{...}`` inside it. In the
    argument, bare ``_`` and spaces are escaped and ``-`` stays a hyphen (not a
    minus), so the text prints as typed. Text with an odd number of unescaped
    ``$`` is drawn as plain text by matplotlib, so it is returned unchanged.

    Args:
        text: The text to rewrite.
        name: Name of the option holding the text, used in error messages.

    Returns:
        The rewritten text.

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


def panel_letter(index: int) -> str:
    """Return the panel label of the ``index``-th row: ``a)``, ``b)``, ..., ``aa)``.

    Args:
        index: Zero-based row index.

    Returns:
        The lower-case letter sequence of the row followed by ``)``.
    """
    letters = ""
    value = index
    while True:
        value, remainder = divmod(value, 26)
        letters = string.ascii_lowercase[remainder] + letters
        if value == 0:
            return f"{letters})"
        value -= 1


# ----------------------------------------------------------------------
# Option validation
# ----------------------------------------------------------------------


def validate_font_size(name: str, size: float | None) -> None:
    """Raise when a font size is given and not positive.

    Args:
        name: Option name, used in the error message.
        size: Font size in points, or ``None``.

    Raises:
        ValueError: If ``size`` is not positive.
    """
    if size is not None and size <= 0:
        raise ValueError(f"{name} must be positive, got {size!r}")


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


def validate_grid_size(grid_size: object) -> int:
    """Return the number of numerical grid points.

    Args:
        grid_size: Requested number of evenly spaced grid values.

    Returns:
        The number as an ``int``.

    Raises:
        TypeError: If ``grid_size`` is not an integer (booleans included).
        ValueError: If ``grid_size`` is smaller than ``2``.
    """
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
    dimension = locality_dimension(locality)
    if dimension is not None and dimension != 1:
        raise ValueError(
            f"{label} is defined over {dimension} dimensions; every cell explains one "
            "feature, so localities must be one-dimensional"
        )
    return locality


def locality_dimension(locality: Locality) -> int | None:
    """Return the point dimension a locality is defined over, when it is known.

    Args:
        locality: Any locality.

    Returns:
        The dimension of a kernel's bandwidth or the number of marginal bin
        dimensions; ``None`` for localities that accept any dimension.
    """
    if isinstance(locality, DegeneratedKernel):
        return int(locality.bandwidth.matrix.shape[0])
    if isinstance(locality, MarginalLocality):
        return len(locality.bin_limits)
    return None


def resolve_panel_labels(panel_labels: bool | Sequence[str]) -> bool | list[str]:
    """Return ``panel_labels`` as a flag or a list of texts.

    Args:
        panel_labels: ``True`` / ``False`` or one text per rendered row.

    Returns:
        The flag, or the texts with their text-font commands rewritten.

    Raises:
        TypeError: If ``panel_labels`` is a single string or holds non-strings.
        ValueError: If a text has an unclosed text-font command.
    """
    if isinstance(panel_labels, bool):
        return panel_labels
    return _texts(panel_labels, "panel_labels")


def resolve_column_titles(column_titles: Sequence[str] | None) -> list[str] | None:
    """Return the column titles as a list.

    Args:
        column_titles: One title per column, or ``None``.

    Returns:
        The titles with their text-font commands rewritten, or ``None``.

    Raises:
        TypeError: If ``column_titles`` is a single string or holds non-strings.
        ValueError: If a text has an unclosed text-font command.
    """
    if column_titles is None:
        return None
    return _texts(column_titles, "column_titles")


def _texts(values: object, name: str) -> list[str]:
    """Return a sequence of strings as a list of rewritten texts."""
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of strings")
    texts: list[str] = []
    for index, value in enumerate(values):
        if not isinstance(value, str):
            raise TypeError(f"{name}[{index}] must be a string, got {type(value).__name__}")
        texts.append(latex_text_to_mathtext(value, f"{name}[{index}]"))
    return texts


def resolve_legend_cell(legend_cell: tuple[int, int] | str | None) -> tuple[int, int] | None:
    """Return the ``(row, col)`` of the single legend, or ``None``.

    Args:
        legend_cell: A pair of integer indices (negative ones count from the
            end), ``"auto"`` for the top-right main cell ``(0, -1)``, or
            ``None``.

    Returns:
        The pair as plain integers, or ``None``.

    Raises:
        TypeError: If ``legend_cell`` is not a pair of integers, ``"auto"`` or
            ``None``.
    """
    if legend_cell is None:
        return None
    if legend_cell == "auto":
        return 0, -1
    if isinstance(legend_cell, str) or not isinstance(legend_cell, Sequence):
        raise TypeError("legend_cell must be a (row, col) pair of integers")
    items = list(legend_cell)
    if len(items) != 2 or any(
        isinstance(item, bool) or not isinstance(item, Integral) for item in items
    ):
        raise TypeError(f"legend_cell must be a (row, col) pair of integers, got {legend_cell!r}")
    row, col = (cast(Integral, item) for item in items)
    return int(row), int(col)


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


def validate_techniques(names: Sequence[str], registry: GenericRegistry[Any]) -> None:
    """Raise when a technique name (or alias) is not registered.

    Args:
        names: Technique names.
        registry: The technique registry.

    Raises:
        ValueError: If a name is unknown; the message lists the techniques.
    """
    unknown = [name for name in names if not registry.contains(name)]
    if unknown:
        known = ", ".join(sorted(registry.keys()))
        raise ValueError(f"unknown technique(s) {unknown}; registered techniques: {known}")


def validate_technique_params(
    params: Mapping[str, Mapping[str, Any] | None], registry: GenericRegistry[Any]
) -> None:
    """Raise when a technique's params hold a name the technique does not use.

    The valid names are the keys of the technique's ``default_params()``.

    Args:
        params: Params by registered technique name (``None`` for none).
        registry: The technique registry.

    Raises:
        TypeError: If the params of a technique are not a mapping.
        ValueError: If a param name is unknown; the message lists the valid
            names.
    """
    for name, technique_params in params.items():
        if technique_params is None:
            continue
        if not isinstance(technique_params, Mapping):
            raise TypeError(f"params of technique {name!r} must be a dict")
        valid = registry.get(name).default_params()
        unknown = sorted(str(key) for key in technique_params if key not in valid)
        if unknown:
            raise ValueError(
                f"unknown param(s) {unknown} for technique {name!r}; "
                f"valid params: {', '.join(sorted(valid))}"
            )


def validate_features(
    features: Sequence[str],
    datasets: Mapping[str, ExplanationContext | None],
    explanations: Mapping[str, FGXplanation] | None,
) -> None:
    """Raise when a feature is not a column of a dataset or a pre-generated axis.

    Args:
        features: Study-feature names.
        datasets: Source contexts by dataset label (``None`` entries skipped).
        explanations: Pre-generated explanations by technique, or ``None``.

    Raises:
        ValueError: If a feature is missing; the message lists the features.
    """
    for label, context in datasets.items():
        if context is None:
            continue
        available = context.configuration_context.base_configuration.features()
        missing = [feature for feature in features if feature not in available]
        if missing:
            raise ValueError(
                f"feature(s) {missing} not in dataset {label!r}; features: {available}"
            )
    for name, explanation in (explanations or {}).items():
        axes = explanation.predictions.grid().keys()
        missing = [feature for feature in features if feature not in axes]
        if missing:
            raise ValueError(f"feature(s) {missing} not in the {name!r} explanation grid")


def validate_class_selector(selector: object, classes: Sequence[str]) -> None:
    """Raise when ``selector`` does not name one of ``classes``.

    Args:
        selector: Class name, class position (negative ones count from the
            end), or ``None`` (the first class).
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
        selector: Class name, class position, or ``None`` (the first class).

    Returns:
        The selected class name.

    Raises:
        TypeError: If ``selector`` is neither ``None``, a string nor an integer.
        ValueError: If ``selector`` names no class.
    """
    validate_class_selector(selector, keys)
    if selector is None:
        return keys[0]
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


def infer_feature_kind(values: np.ndarray) -> FeatureKind:
    """Return the feature kind of grid values from their dtype.

    Args:
        values: Study-feature grid values.

    Returns:
        ``NUMERICAL`` for real numbers, ``CATEGORICAL`` otherwise.
    """
    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.number) and not np.issubdtype(array.dtype, np.bool_):
        return FeatureKind.NUMERICAL
    return FeatureKind.CATEGORICAL


def observed_categories(values: ArrayLike) -> list[Any]:
    """Return the distinct values, sorted when they are mutually comparable.

    Unsortable mixtures keep their order of first appearance, like
    :meth:`CategoricalFeatureConfiguration.from_default`.

    Args:
        values: Category values.

    Returns:
        The distinct categories.
    """
    unique = list(dict.fromkeys(np.asarray(values, dtype=object).reshape(-1).tolist()))
    try:
        return sorted(unique)
    except TypeError:
        return unique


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


def normalize_techniques(
    techniques: str | Sequence[str | tuple[str, dict[str, Any]]],
) -> tuple[list[str], dict[str, dict[str, Any] | None]]:
    """Split technique entries into ordered names and per-name params.

    Args:
        techniques: One technique name, or technique names and
            ``(name, params)`` pairs.

    Returns:
        ``(names, params by name)``.

    Raises:
        ValueError: If ``techniques`` is empty.
    """
    entries: list[str | tuple[str, dict[str, Any]]] = (
        [techniques] if isinstance(techniques, str) else list(techniques)
    )
    if not entries:
        raise ValueError("techniques is empty; give at least one technique")
    names: list[str] = []
    params: dict[str, dict[str, Any] | None] = {}
    for entry in entries:
        if isinstance(entry, tuple):
            name, entry_params = entry
        else:
            name, entry_params = entry, None
        names.append(name)
        params[name] = entry_params
    return names, params


def normalize_source(
    source: ExplanationContext | Mapping[str, Any],
) -> tuple[dict[str, ExplanationContext | None], dict[str, FGXplanation] | None]:
    """Return the datasets and pre-generated explanations of a grid-plot source.

    Args:
        source: An ``ExplanationContext``, a mapping of dataset label to
            ``ExplanationContext``, or a mapping of technique name to a
            pre-generated ``FGXplanation``.

    Returns:
        ``(contexts by dataset label, explanations by technique or None)``.

    Raises:
        TypeError: If ``source`` or its values have another type.
        ValueError: If ``source`` is an empty mapping.
    """
    if isinstance(source, ExplanationContext):
        return {DEFAULT_DATASET_LABEL: source}, None
    if isinstance(source, Mapping):
        if not source:
            raise ValueError("source mapping must not be empty")
        values = list(source.values())
        if all(isinstance(value, FGXplanation) for value in values):
            return {DEFAULT_DATASET_LABEL: None}, dict(source)
        if all(isinstance(value, ExplanationContext) for value in values):
            return dict(source), None
        raise TypeError("source dict values must be ExplanationContext or FGXplanation")
    raise TypeError("source must be an ExplanationContext or a mapping")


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
    n_points: int | None = None,
    period: float | None = None,
    smoothing: float | None = None,
    *,
    kernel: str = "gaussian",
    bandwidth_factor: float = 1.0,
) -> FeatureConfiguration:
    """Return the default configuration of a feature the source does not configure.

    A categorical feature studies its observed categories
    (:meth:`CategoricalFeatureConfiguration.from_default`); a numerical one an
    evenly spaced grid over its observed range
    (:meth:`NumericalFeatureConfiguration.from_default`).

    Args:
        dataframe: Reference dataset.
        feature: Feature name.
        categorical: Whether the feature is categorical.
        n_points: Number of numerical grid values (library default if ``None``).
        period: Period of a cyclic numerical feature, or ``None``.
        smoothing: Aitchison-Aitken ``lambda`` of a categorical feature
            (library default if ``None``).
        kernel: Base kernel of a numerical feature's l-PDP kernel.
        bandwidth_factor: Factor applied to a numerical feature's Silverman
            width.

    Returns:
        The feature configuration.

    Raises:
        ValueError: If the column is missing, has NaN values, or does not suit
            the configuration (e.g. a non-numeric cyclic feature), if
            ``smoothing`` exceeds ``(gamma - 1) / gamma``, or ``kernel`` or
            ``bandwidth_factor`` is invalid.
    """
    if categorical:
        if smoothing is None:
            return CategoricalFeatureConfiguration.from_default(dataframe, feature)
        return CategoricalFeatureConfiguration.from_default(dataframe, feature, smoothing=smoothing)
    return NumericalFeatureConfiguration.from_default(
        dataframe,
        feature,
        n_points=n_points,
        period=period,
        kernel=kernel,
        bandwidth_factor=bandwidth_factor,
    )


def configured_feature(context: ExplanationContext, feature: str) -> FeatureConfiguration | None:
    """Return the configuration a context gives ``feature``, if it studies it.

    Args:
        context: An explanation context.
        feature: Feature name.

    Returns:
        The feature's configuration, or ``None`` when the context does not
        study it.
    """
    for configuration in context.configuration_context.feature_configurations:
        if configuration.study_feature == feature:
            return configuration
    return None


def studies_only(context: ExplanationContext, feature: str) -> bool:
    """Return whether ``context`` studies exactly the single feature ``feature``.

    Args:
        context: An explanation context.
        feature: Feature name.

    Returns:
        ``True`` when the context's study set is ``[feature]``.
    """
    return context.configuration_context.features_to_study() == [feature]


def copy_with_localities(
    source: ExplanationContext, localities: Mapping[str, Locality]
) -> ExplanationContext:
    """Return a context like ``source`` with ``localities`` registered on top.

    The copy shares the source's configuration and prediction context (so the
    model is not called again) and starts from every locality registered on
    the source, aliases included; ``localities`` then replace or add entries.
    The source context is not modified.

    Args:
        source: The context to copy.
        localities: Localities to register by name.

    Returns:
        The new context.
    """
    context = ExplanationContext(source.configuration_context)
    context.prediction_context = source.prediction_context
    registry = context.locality_context.registry
    for name in registry.keys():
        registry.remove(name)
    source_registry = source.locality_context.registry
    for name in source_registry.keys():
        registry.register(name, source_registry.get(name), aliases=source_registry.aliases(name))
    replace_localities(context, localities)
    return context


def replace_localities(context: ExplanationContext, localities: Mapping[str, Locality]) -> None:
    """Register ``localities`` on ``context``, replacing entries of the same name.

    Args:
        context: The context to modify.
        localities: Localities to register by name.
    """
    registry = context.locality_context.registry
    for name, locality in localities.items():
        if registry.contains(name):
            registry.remove(name)
        registry.register(name, locality)


def close_figure(canvas: Canvas) -> bool:
    """Close the pyplot figure of a matplotlib canvas, freeing its memory.

    Args:
        canvas: The figure-level canvas of a rendered plot.

    Returns:
        ``True`` when a matplotlib figure was closed, ``False`` for any other
        canvas (plotly figures need no closing).
    """
    if not isinstance(canvas, MatplotlibCanvas):
        return False
    import matplotlib.pyplot as plt

    plt.close(canvas.figure())
    return True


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


# ----------------------------------------------------------------------
# Figure decorations
# ----------------------------------------------------------------------

PLOTLY_PANEL_SHIFT = -45
"""Pixel offset of plotly panel labels from the left edge of the first column."""


def resolve_feature_limits(
    limits: Mapping[str, Sequence[float]] | None,
) -> dict[str, tuple[float, float]]:
    """Return the ``feature_limits`` option as ``{feature: (low, high)}``.

    Args:
        limits: An x range per feature, or ``None``.

    Returns:
        The ranges as float pairs (empty when ``limits`` is ``None``).

    Raises:
        TypeError: If ``limits`` is not a mapping.
        ValueError: If a range is not two finite numbers with ``low < high``.
    """
    if limits is None:
        return {}
    if not isinstance(limits, Mapping):
        raise TypeError("feature_limits must be a mapping of feature to (low, high)")
    resolved: dict[str, tuple[float, float]] = {}
    for feature, bounds in limits.items():
        pair = tuple(float(value) for value in bounds)
        if len(pair) != 2 or not all(np.isfinite(pair)) or not pair[0] < pair[1]:
            raise ValueError(
                f"feature_limits[{feature!r}] must be two finite numbers (low, high) "
                f"with low < high, got {bounds!r}"
            )
        resolved[str(feature)] = (pair[0], pair[1])
    return resolved


def style_cell_axes(
    canvas: Canvas, limits: tuple[float, float] | None, *, show_ticks: bool
) -> None:
    """Set the x range of a cell and, when ``show_ticks`` is false, remove its ticks.

    Args:
        canvas: A matplotlib or plotly cell canvas.
        limits: The x range, or ``None`` to keep it.
        show_ticks: Keep the tick marks and numbers of both axes.
    """
    if isinstance(canvas, MatplotlibCanvas):
        axes = canvas.ax()
        if limits is not None:
            axes.set_xlim(*limits)
        if not show_ticks:
            axes.set_xticks([])
            axes.set_yticks([])
    elif isinstance(canvas, PlotlyCanvas):
        figure = canvas.fig()
        if limits is not None:
            figure.update_xaxes(range=list(limits), autorange=False)
        if not show_ticks:
            figure.update_xaxes(showticklabels=False, ticks="")
            figure.update_yaxes(showticklabels=False, ticks="")


def set_x_ticks(canvas: Canvas, ticks: Mapping[float, str]) -> None:
    """Set explicit x ticks (position -> text) on a cell of either backend.

    Args:
        canvas: A matplotlib or plotly cell canvas.
        ticks: Tick texts by tick position.
    """
    if isinstance(canvas, MatplotlibCanvas):
        canvas.ax().set_xticks(list(ticks.keys()), list(ticks.values()))
    elif isinstance(canvas, PlotlyCanvas):
        canvas.fig().update_xaxes(
            tickmode="array", tickvals=list(ticks.keys()), ticktext=list(ticks.values())
        )


def matplotlib_axes(canvases: Iterable[Canvas | None]) -> list[Axes]:
    """Return the axes of the matplotlib canvases among ``canvases``.

    Args:
        canvases: Cell canvases (``None`` and plotly canvases are skipped).

    Returns:
        The axes, in the order of ``canvases``.
    """
    return [canvas.ax() for canvas in canvases if isinstance(canvas, MatplotlibCanvas)]


def resize_legend(axes: Axes, size: float) -> None:
    """Set the text size of an axes' legend, if it has one.

    Args:
        axes: Matplotlib axes.
        size: Font size in points.
    """
    legend = axes.get_legend()
    if legend is None:
        return
    for text in legend.get_texts():
        text.set_fontsize(size)
    legend.get_title().set_fontsize(size)


def single_matplotlib_legend(canvases: Iterable[Canvas | None], target: Canvas) -> None:
    """Gather every legend entry of ``canvases`` into one legend on ``target``.

    The entries of the existing legends and the labelled artists (e.g. stacked
    class areas) are listed once per label, in order of first appearance; the
    existing legends are removed. Nothing is drawn when there is no entry.

    Args:
        canvases: Every cell of the figure.
        target: The cell that holds the legend.
    """
    entries: dict[str, Any] = {}
    for axes in matplotlib_axes(canvases):
        legend = axes.get_legend()
        if legend is not None:
            for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=False):
                entries.setdefault(text.get_text(), handle)
            legend.remove()
        handles, labels = axes.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            entries.setdefault(label, handle)
    targets = matplotlib_axes([target])
    if entries and targets:
        targets[0].legend(
            list(entries.values()),
            list(entries.keys()),
            loc="upper right",
            fontsize="x-small",
            framealpha=0.6,
        )


def matplotlib_panel_labels(
    canvases: Sequence[Canvas | None], texts: Sequence[str], size: float | str
) -> None:
    """Write panel labels, horizontally, as the y labels of the first-column cells.

    Args:
        canvases: The first cell of every rendered row, in row order.
        texts: One label per row (extra canvases or texts are ignored).
        size: Font size in points, or a matplotlib size name.
    """
    for canvas, text in zip(canvases, texts, strict=False):
        for axes in matplotlib_axes([canvas]):
            axes.set_ylabel(text, rotation=0, ha="right", va="center", labelpad=12, fontsize=size)


def share_distribution_y_matplotlib(canvases: Iterable[Canvas | None], factor: float) -> None:
    """Give every matplotlib distribution cell one common y range (the tallest column).

    Independent auto-scaling rescales each histogram, so a bar of the same
    height means a different count per column. With a shared range (and equal
    N) the columns become directly comparable. The range is read from the
    drawn data limits so it covers bars and overlaid curves.

    Args:
        canvases: The distribution cells.
        factor: Headroom: the tallest drawing fills ``1 - factor`` of the height.
    """
    axes = matplotlib_axes(canvases)
    ymax = finite_max([float(ax.dataLim.ymax) for ax in axes])
    if ymax <= 0.0:
        return
    top = ymax / (1.0 - factor) if 0.0 < factor < 1.0 else ymax
    for ax in axes:
        ax.set_ylim(0.0, top)


def share_distribution_y_plotly(canvases: Iterable[Canvas | None]) -> None:
    """Give every plotly distribution cell the largest y range set on any of them.

    The distribution box sets each cell's range (with its headroom) on the
    cell's staging figure; the largest top is applied to every cell.

    Args:
        canvases: The distribution cells (staging figures, before the merge).
    """
    figures = [canvas.fig() for canvas in canvases if isinstance(canvas, PlotlyCanvas)]
    tops = [figure.layout.yaxis.range[1] for figure in figures if figure.layout.yaxis.range]
    top = finite_max(tops)
    if top <= 0.0:
        return
    for figure in figures:
        figure.update_yaxes(range=[0.0, top])


def place_plotly_legend(figure: Any, cell: tuple[int, int]) -> None:
    """Draw a merged plotly figure's legend inside the top-right corner of a cell.

    Args:
        figure: The merged ``plotly.graph_objects.Figure``.
        cell: Zero-based ``(row, col)`` of the cell.
    """
    subplot = figure.get_subplot(cell[0] + 1, cell[1] + 1)
    figure.update_layout(
        legend={
            "x": float(subplot.xaxis.domain[1]),
            "y": float(subplot.yaxis.domain[1]),
            "xanchor": "right",
            "yanchor": "top",
            "bgcolor": "rgba(255, 255, 255, 0.6)",
        }
    )


def plotly_panel_labels(figure: Any, texts: Sequence[str], size: float) -> None:
    """Write panel labels as annotations left of each row's first cell.

    Args:
        figure: The merged ``plotly.graph_objects.Figure``.
        texts: One label per rendered row, top to bottom.
        size: Font size in points.
    """
    for row, text in enumerate(texts):
        figure.add_annotation(
            text=text,
            xref="x domain",
            yref="y domain",
            x=0.0,
            y=0.5,
            xanchor="right",
            yanchor="middle",
            xshift=PLOTLY_PANEL_SHIFT,
            showarrow=False,
            font_size=size,
            row=row + 1,
            col=1,
        )
    figure.update_layout(margin_l=max(int(figure.layout.margin.l or 0), 90))


def plotly_column_titles(figure: Any, titles: Sequence[str], size: float) -> None:
    """Write column titles as annotations over each column's top cell.

    Args:
        figure: The merged ``plotly.graph_objects.Figure``.
        titles: One title per column, left to right.
        size: Font size in points.
    """
    for col, title in enumerate(titles):
        figure.add_annotation(
            text=title,
            xref="x domain",
            yref="y domain",
            x=0.5,
            y=1.0,
            xanchor="center",
            yanchor="bottom",
            yshift=4,
            showarrow=False,
            font_size=size,
            row=1,
            col=col + 1,
        )
    top = int(figure.layout.margin.t or 0)
    figure.update_layout(margin_t=max(top, int(25 + 1.6 * size)))
