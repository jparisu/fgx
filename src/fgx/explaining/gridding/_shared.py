"""Package-private helpers of :mod:`fgx.explaining.gridding`.

- the grid layout: the coordinate kinds rows and columns bind to, the rows of
  techniques, and the coordinate of every cell;
- text: LaTeX text-font commands rewritten into matplotlib mathtext for axis
  labels, tick texts, panel labels and column titles;
- options: font sizes, panel labels, column titles, the legend cell, the
  feature limits and the contexts of a grid.
"""

from __future__ import annotations

import re
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, cast

import numpy as np

from fgx.coring import ExplanationContext
from fgx.explaining.canvasing._shared import is_layer_entry

DEFAULT_DATASET_LABEL = "dataset"
"""Dataset label of a single :class:`ExplanationContext` source."""


DIMENSION_KINDS = ("technique", "feature", "dataset")
"""Coordinate kinds that rows and columns may bind to."""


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


@dataclass(frozen=True)
class Coordinate:
    """What one grid cell explains.

    Attributes:
        technique: Index of the row of techniques the cell draws.
        feature: The explained feature.
        dataset: The dataset label.
    """

    technique: int
    feature: str
    dataset: str


@dataclass(frozen=True)
class Binding:
    """The dimensions bound to the rows and the columns of a grid.

    Attributes:
        rows_kind: Coordinate kind of the rows (``technique`` / ``feature`` /
            ``dataset``).
        cols_kind: Coordinate kind of the columns.
        entries: The values of every coordinate kind, in order (technique
            indices, feature names, dataset labels).
        labels: The display label of every value of every kind.
    """

    rows_kind: str
    cols_kind: str
    entries: Mapping[str, Sequence[Any]]
    labels: Mapping[str, Sequence[str]]

    def rows(self) -> int:
        """Return the number of main rows."""
        return len(self.entries[self.rows_kind])

    def cols(self) -> int:
        """Return the number of columns."""
        return len(self.entries[self.cols_kind])

    def row_labels(self) -> list[str]:
        """Return the display label of every row."""
        return list(self.labels[self.rows_kind])

    def coordinate(self, row: int, col: int) -> Coordinate:
        """Return the coordinate of the cell at ``(row, col)``.

        The kind bound to neither rows nor columns takes its single value.
        """
        values = {kind: entries[0] for kind, entries in self.entries.items()}
        values[self.rows_kind] = self.entries[self.rows_kind][row]
        values[self.cols_kind] = self.entries[self.cols_kind][col]
        return Coordinate(
            technique=int(values["technique"]),
            feature=str(values["feature"]),
            dataset=str(values["dataset"]),
        )


def bind(
    rows_kind: str,
    cols_kind: str,
    entries: Mapping[str, Sequence[Any]],
    labels: Mapping[str, Sequence[str]],
) -> Binding:
    """Bind two coordinate kinds to the rows and the columns; the third must be single-valued.

    Args:
        rows_kind: Coordinate kind of the rows.
        cols_kind: Coordinate kind of the columns.
        entries: The values of every coordinate kind.
        labels: The display label of every value.

    Returns:
        The binding.

    Raises:
        ValueError: If rows and columns bind the same kind, or the third kind
            has several values.
    """
    if rows_kind == cols_kind:
        raise ValueError("row and column dimensions must be of different kinds")
    for kind in DIMENSION_KINDS:
        if kind not in (rows_kind, cols_kind) and len(entries[kind]) != 1:
            raise ValueError(f"{kind!r} has multiple values but is not bound to rows or columns")
    return Binding(rows_kind, cols_kind, entries, labels)


def technique_rows(techniques: object) -> list[list[Any]]:
    """Return the techniques of a grid as rows of technique entries.

    A row is a list of entries, drawn in one cell in order; a plain entry (a
    name, a ``(name, params)`` pair or a layer) is a row of one. A single entry
    is one row.

    Args:
        techniques: One entry, or a list of rows and entries.

    Returns:
        The rows.

    Raises:
        TypeError: If ``techniques`` is neither an entry nor a list.
        ValueError: If there is no row or a row is empty.
    """
    if is_layer_entry(techniques):
        return [[techniques]]
    if not isinstance(techniques, Sequence):
        raise TypeError(f"techniques must be a technique or a list of them, got {techniques!r}")
    rows: list[list[Any]] = []
    for index, item in enumerate(techniques):
        if isinstance(item, list):
            if not item:
                raise ValueError(f"techniques[{index}] is an empty row")
            rows.append(list(item))
        else:
            rows.append([item])
    if not rows:
        raise ValueError("techniques is empty; give at least one technique")
    return rows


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
# Options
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


def normalize_contexts(
    contexts: Any,
) -> tuple[dict[str, dict[str, ExplanationContext]], list[str]]:
    """Return the contexts of a grid plot by dataset label and feature, and the features.

    Args:
        contexts: One :class:`ExplanationContext`, a sequence of them (one
            dataset), or a mapping of dataset label to a context or a sequence
            of contexts. Each context studies exactly one feature.

    Returns:
        ``({label: {feature: context}}, features)``; the features are in the
        order of the first dataset.

    Raises:
        TypeError: If ``contexts`` or an entry has another type.
        ValueError: If there is no context, a context does not study exactly
            one feature, a dataset explains a feature twice, or the datasets
            explain different features.
    """
    if isinstance(contexts, Mapping):
        if not contexts:
            raise ValueError("contexts mapping must not be empty")
        datasets = {
            str(label): _context_list(value, str(label)) for label, value in contexts.items()
        }
    else:
        datasets = {DEFAULT_DATASET_LABEL: _context_list(contexts, DEFAULT_DATASET_LABEL)}
    by_feature: dict[str, dict[str, ExplanationContext]] = {}
    for label, entries in datasets.items():
        features: dict[str, ExplanationContext] = {}
        for context in entries:
            studied = context.configuration.features_to_study()
            if len(studied) != 1:
                raise ValueError(
                    "every context of a grid plot must study exactly one feature; a context of "
                    f"dataset {label!r} studies {studied}"
                )
            if studied[0] in features:
                raise ValueError(f"dataset {label!r} explains feature {studied[0]!r} twice")
            features[studied[0]] = context
        by_feature[label] = features
    order = list(next(iter(by_feature.values())))
    for label, features in by_feature.items():
        if set(features) != set(order):
            raise ValueError(
                f"every dataset must explain the same features: dataset {label!r} explains "
                f"{list(features)}, but {order} were expected"
            )
    return by_feature, order


def _context_list(value: object, label: str) -> list[ExplanationContext]:
    """Return the contexts of one dataset as a non-empty list."""
    if isinstance(value, ExplanationContext):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, str):
        entries = list(value)
        if not entries:
            raise ValueError(f"dataset {label!r} has no context")
        for entry in entries:
            if not isinstance(entry, ExplanationContext):
                raise TypeError(
                    f"dataset {label!r} must hold ExplanationContext objects, "
                    f"got {type(entry).__name__}"
                )
        return entries
    raise TypeError(
        "contexts must be an ExplanationContext, a sequence of them, or a mapping of dataset "
        f"label to them; got {type(value).__name__}"
    )
