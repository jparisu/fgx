"""Settings of one application run, shared by the command line and the web app."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from functools import partial
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

from fgx._applying._shared import (
    EXPLAIN_SPLITS,
    FORMATS,
    KERNELS,
    MAX_SEED,
    MISSING_STRATEGIES,
    PROBLEM_TYPES,
    TASKS,
    TECHNIQUE_ALIASES,
    check_techniques,
    json_value,
    technique_names,
)
from fgx.datasetting import MODEL_PRESETS, dataset_names
from fgx.explaining.layering import LayerRegistry


@dataclass(frozen=True)
class ApplicationConfiguration:
    """Every setting of a run: data, model, explanations and figure.

    The fields are the keys of the configuration mapping that the web app sends
    to :func:`fgx._applying.json_api.run_json` and that the ``fgx plot`` command
    builds from its options. Build it with keywords or from a mapping with
    :meth:`from_mapping`; every value is checked on construction. Lists become
    tuples and mappings become read-only.

    Args:
        dataset: Name of a bundled dataset (see
            :func:`~fgx.datasetting.dataset_names`), or ``None`` when the run
            gets a table.
        target: Target column. ``None`` uses the dataset's default target; a
            table needs one.
        task: ``"auto"``, ``"regression"`` or ``"classification"``. ``"auto"``
            uses the bundled dataset's task for its default target, otherwise
            classification for a text target or a numeric target with at most 10
            distinct whole numbers, and regression for any other target.
        features: Features to explain. Empty: up to three, the ones that change
            the model's predictions most.
        categorical_features: Every numeric column to treat as categorical (text
            columns always are). ``None`` uses the dataset metadata, or for a
            table the numeric columns with at most two distinct whole numbers.
        cyclic_features: Period of every cyclic column, for example
            ``{"mnth": 12}``. ``None`` uses the dataset metadata (none for a
            table).
        drop_columns: Columns removed before anything else.
        missing: ``"impute"`` fills missing feature values with the training
            median or most frequent value; ``"drop"`` removes their rows.
        max_rows: Size of the random sample of rows taken before fitting, at
            least ``10``; ``None`` keeps every row.
        test_size: Fraction of rows held out to score the model, in ``[0, 1)``.
        explain_split: Rows the explanations average over: ``"test"``,
            ``"train"`` or ``"all"``. ``"test"`` needs ``test_size > 0``.
        explain_rows: Size of the random sample of explained rows, at least
            ``1``; ``None`` explains every row.
        model: Model preset (see :data:`~fgx.datasetting.MODEL_PRESETS`).
        model_parameters: Hyperparameters that override the preset defaults.
            JSON lists are accepted where the presets use tuples (for example
            ``hidden_layer_sizes``).
        scale_numeric: Standardize the numeric columns; ``None`` uses the preset
            default.
        techniques: Technique names; ``None`` uses the task defaults
            (``PDP``, ``m-PDP`` and ``l-PDP`` for regression, ``class-dist``,
            ``PDP-class`` and ``l-PDP-class`` for classification).
        grid_size: Number of grid values of a numerical feature, ``2`` to ``500``.
        kernel: Base kernel of the l-PDP: ``"gaussian"``, ``"epanechnikov"``,
            ``"triangular"`` or ``"uniform"``.
        bandwidth_factor: Positive factor applied to the Silverman widths of the
            l-PDP kernel.
        categorical_smoothing: Aitchison-Aitken ``lambda`` of the categorical
            kernel, in ``[0, 1]`` and at most ``(gamma - 1) / gamma`` for a
            feature with ``gamma`` categories.
        class_name: Class drawn by the one-class techniques (``PDP``, ``l-PDP``,
            ...) of a classifier; ``None`` draws the default class (the
            second of two, the first otherwise).
        distribution: Draw the distribution row.
        format: Figure format: ``"png"``, ``"svg"``, ``"pdf"`` or ``"html"``
            (interactive, needs the plotly extra).
        dpi: Resolution of a PNG figure, ``30`` to ``600``.
        width: Figure width in inches, in ``(0, 50]``; ``None`` for the default.
        height: Figure height in inches, in ``(0, 50]``; ``None`` for the default.
        seed: Seed of every random step, ``0`` to ``2**32 - 1``.

    Raises:
        TypeError: If a value has the wrong type.
        ValueError: If a value is out of range or unknown, or two settings
            contradict each other.
    """

    dataset: str | None = "bike_sharing"
    target: str | None = None
    task: str = "auto"
    features: tuple[str, ...] = ()
    categorical_features: tuple[str, ...] | None = None
    cyclic_features: Mapping[str, float] | None = field(default=None, hash=False)
    drop_columns: tuple[str, ...] = ()
    missing: str = "impute"
    max_rows: int | None = 2000
    test_size: float = 0.3
    explain_split: str = "test"
    explain_rows: int | None = 300
    model: str = "random_forest"
    model_parameters: Mapping[str, Any] = field(default_factory=dict, hash=False)
    scale_numeric: bool | None = None
    techniques: tuple[str, ...] | None = None
    grid_size: int = 50
    kernel: str = "gaussian"
    bandwidth_factor: float = 1.0
    categorical_smoothing: float = 0.1
    class_name: str | None = None
    distribution: bool = True
    format: str = "png"
    dpi: int = 110
    width: float | None = None
    height: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        """Check every value, normalize the containers and check the combinations."""
        for item in fields(self):
            check = _CHECKS[item.name]
            object.__setattr__(self, item.name, check(item.name, getattr(self, item.name)))
        _check_combinations(self)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ApplicationConfiguration:
        """Build a configuration from a mapping such as parsed JSON.

        Omitted keys take their defaults.

        Args:
            mapping: Setting names and values.

        Returns:
            The configuration.

        Raises:
            TypeError: If ``mapping`` is not a mapping or a value has the wrong
                type.
            ValueError: If a key is unknown or a value is invalid.
        """
        if not isinstance(mapping, Mapping):
            raise TypeError(f"the configuration must be a mapping, got {type(mapping).__name__}")
        unknown = sorted(str(key) for key in mapping if key not in _CHECKS)
        if unknown:
            raise ValueError(f"Unknown setting(s) {unknown}; known settings: {sorted(_CHECKS)}")
        return cls(**{str(key): value for key, value in mapping.items()})

    def to_mapping(self) -> dict[str, Any]:
        """Return the settings as a JSON-ready mapping.

        Returns:
            Every setting, with tuples as lists and mappings as dicts.
            :meth:`from_mapping` turns it back into an equal configuration.
        """
        return {item.name: json_value(getattr(self, item.name)) for item in fields(self)}


# ----------------------------------------------------------------------
# Value checks
# ----------------------------------------------------------------------


def _choice(name: str, value: object, *, choices: tuple[str, ...]) -> str:
    """Return ``value`` when it is one of ``choices``."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {value!r}")
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}; got {value!r}")
    return value


def _optional_text(name: str, value: object) -> str | None:
    """Return ``value`` when it is ``None`` or a non-empty string."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null, got {value!r}")
    if value == "":
        raise ValueError(f"{name} must not be empty; use null instead")
    return value


def _dataset(name: str, value: object) -> str | None:
    """Return a bundled dataset name, or ``None``."""
    text = _optional_text(name, value)
    if text is not None and text not in dataset_names():
        raise ValueError(f"Unknown dataset {text!r}; choose one of {', '.join(dataset_names())}")
    return text


def _names(name: str, value: object) -> tuple[str, ...]:
    """Return a list of distinct non-empty column names as a tuple."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list of column names, got {value!r}")
    for item in value:
        if not isinstance(item, str) or item == "":
            raise TypeError(f"{name} must hold non-empty strings, got {item!r}")
    duplicated = sorted({item for item in value if value.count(item) > 1})
    if duplicated:
        raise ValueError(f"{name} lists {duplicated} more than once")
    return tuple(value)


def _optional_names(name: str, value: object) -> tuple[str, ...] | None:
    """Return :func:`_names` of ``value``, or ``None``."""
    return None if value is None else _names(name, value)


def _periods(name: str, value: object) -> Mapping[str, float] | None:
    """Return a read-only mapping of column name to a positive finite period, or ``None``."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must map column names to periods, got {value!r}")
    periods: dict[str, float] = {}
    for column, period in value.items():
        if not isinstance(column, str) or column == "":
            raise TypeError(f"{name} must use non-empty column names, got {column!r}")
        periods[column] = _number(f"{name}[{column!r}]", period, low=0.0, low_open=True)
    return MappingProxyType(periods)


def _parameters(name: str, value: object) -> Mapping[str, Any]:
    """Return a read-only mapping of hyperparameter name to value."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must map hyperparameter names to values, got {value!r}")
    for key in value:
        if not isinstance(key, str) or key == "":
            raise TypeError(f"{name} must use non-empty names, got {key!r}")
    return MappingProxyType(dict(value))


def _techniques(name: str, value: object) -> tuple[str, ...] | None:
    """Return the canonical names of the given techniques, or ``None``."""
    if value is None:
        return None
    names = _names(name, value)
    if not names:
        raise ValueError(f"{name} must list at least one technique, or be null for the defaults")
    return tuple(_canonical_technique(item) for item in names)


def _canonical_technique(technique: str) -> str:
    """Return the registry name of a technique offered for some task, or raise."""
    offered = set(technique_names("regression")) | set(technique_names("classification"))
    for canonical in sorted(offered):
        aliases = TECHNIQUE_ALIASES.get(canonical) or LayerRegistry.aliases(canonical)
        if technique == canonical or technique in aliases:
            return canonical
    raise ValueError(f"Unknown technique {technique!r}; choose among {sorted(offered)}")


def _boolean(name: str, value: object) -> bool:
    """Return ``value`` when it is a boolean."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be true or false, got {value!r}")
    return value


def _optional_boolean(name: str, value: object) -> bool | None:
    """Return ``value`` when it is a boolean or ``None``."""
    return None if value is None else _boolean(name, value)


def _number(
    name: str,
    value: object,
    *,
    low: float | None = None,
    high: float | None = None,
    low_open: bool = False,
    high_open: bool = False,
) -> float:
    """Return ``value`` as a finite float inside the given bounds."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {number}")
    below = low is not None and (number <= low if low_open else number < low)
    above = high is not None and (number >= high if high_open else number > high)
    if below or above:
        raise ValueError(f"{name} must be {_range_text(low, high, low_open, high_open)}")
    return number


def _optional_number(name: str, value: object, **bounds: Any) -> float | None:
    """Return :func:`_number` of ``value``, or ``None``."""
    return None if value is None else _number(name, value, **bounds)


def _integer(name: str, value: object, *, low: int, high: int | None = None) -> int:
    """Return ``value`` as an integer inside ``[low, high]``.

    A float with an integral value (``50.0``) is accepted, as JSON numbers may be
    written either way.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a whole number, got {value!r}")
    if isinstance(value, Integral):
        number = int(value)
    elif float(value).is_integer():
        number = int(float(value))
    else:
        raise TypeError(f"{name} must be a whole number, got {value!r}")
    if number < low or (high is not None and number > high):
        raise ValueError(f"{name} must be {_range_text(low, high, False, False)}, got {number}")
    return number


def _optional_integer(name: str, value: object, **bounds: Any) -> int | None:
    """Return :func:`_integer` of ``value``, or ``None``."""
    return None if value is None else _integer(name, value, **bounds)


def _range_text(low: float | None, high: float | None, low_open: bool, high_open: bool) -> str:
    """Return a readable range such as ``between 2 and 500`` or ``greater than 0``."""
    if low is not None and high is not None and not low_open and not high_open:
        return f"between {low:g} and {high:g}"
    parts = []
    if low is not None:
        parts.append(f"greater than {low:g}" if low_open else f"at least {low:g}")
    if high is not None:
        parts.append(f"less than {high:g}" if high_open else f"at most {high:g}")
    return " and ".join(parts)


_CHECKS: dict[str, Callable[[str, Any], Any]] = {
    "dataset": _dataset,
    "target": _optional_text,
    "task": partial(_choice, choices=TASKS),
    "features": _names,
    "categorical_features": _optional_names,
    "cyclic_features": _periods,
    "drop_columns": _names,
    "missing": partial(_choice, choices=MISSING_STRATEGIES),
    "max_rows": partial(_optional_integer, low=10),
    "test_size": partial(_number, low=0.0, high=1.0, high_open=True),
    "explain_split": partial(_choice, choices=EXPLAIN_SPLITS),
    "explain_rows": partial(_optional_integer, low=1),
    "model": partial(_choice, choices=MODEL_PRESETS),
    "model_parameters": _parameters,
    "scale_numeric": _optional_boolean,
    "techniques": _techniques,
    "grid_size": partial(_integer, low=2, high=500),
    "kernel": partial(_choice, choices=tuple(KERNELS)),
    "bandwidth_factor": partial(_number, low=0.0, low_open=True),
    "categorical_smoothing": partial(_number, low=0.0, high=1.0),
    "class_name": _optional_text,
    "distribution": _boolean,
    "format": partial(_choice, choices=FORMATS),
    "dpi": partial(_integer, low=30, high=600),
    "width": partial(_optional_number, low=0.0, high=50.0, low_open=True),
    "height": partial(_optional_number, low=0.0, high=50.0, low_open=True),
    "seed": partial(_integer, low=0, high=MAX_SEED),
}
"""Check and normalization of every setting, by name."""


# ----------------------------------------------------------------------
# Combinations
# ----------------------------------------------------------------------


def _check_combinations(configuration: ApplicationConfiguration) -> None:
    """Raise when two settings contradict each other."""
    _check_columns(configuration)
    if configuration.explain_split == "test" and configuration.test_size == 0.0:
        raise ValueError(
            "With a test_size of 0 there are no test rows: explain the train rows or all rows"
        )
    if configuration.class_name is not None and configuration.task == "regression":
        raise ValueError("class_name only applies to classification")
    if configuration.techniques is not None and configuration.task in PROBLEM_TYPES:
        check_techniques(configuration.techniques, configuration.task)


def _check_columns(configuration: ApplicationConfiguration) -> None:
    """Raise when a column is used in two incompatible roles."""
    dropped = set(configuration.drop_columns)
    both = sorted(set(configuration.features) & dropped)
    if both:
        raise ValueError(f"{both} cannot be both explained and dropped")
    categorical = set(configuration.categorical_features or ())
    both = sorted(categorical & set(configuration.cyclic_features or {}))
    if both:
        raise ValueError(f"{both} cannot be both categorical and cyclic")
    target = configuration.target
    if target is not None and (target in configuration.features or target in dropped):
        raise ValueError(f"The target {target!r} cannot be explained or dropped")
