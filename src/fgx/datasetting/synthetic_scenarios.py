"""Synthetic datasets and closed-form toy models of the paper (Section 2).

The paper illustrates every technique with the toy model

``g(x1, x2) = sin(x1) + x2``  (paper Eq. (4))

evaluated on synthetic datasets of 500 instances with ``x1, x2`` in
``[-pi, pi]``, built from the uniform distribution ``U(-pi, pi)`` and the
normal ``N(0, sigma^2)`` truncated to ``[-pi, pi]`` (out-of-range draws are
redrawn, never clipped):

- ``"uniform"``: ``x1, x2 ~ U(-pi, pi)``, independent;
- ``"non_uniform_x2"``: ``x1 ~ U(-pi, pi)``, ``x2 ~ N_[-pi, pi](0, sigma^2)``;
- ``"non_uniform_x1"``: ``x1 ~ N_[-pi, pi](0, sigma^2)``, ``x2 ~ U(-pi, pi)``;
- ``"correlation"``: ``x1 ~ U(-pi, pi)`` and
  ``x2 ~ U(max(-pi, x1 - w), min(pi, x1 + w))`` with half-width ``w``.

The paper uses ``sigma = 2 pi / 5`` and ``w = pi / 2``. The classification
version uses the probability model ``g_c = s(g)`` with ``s`` the sigmoid
(paper Eq. (9)) and the label ``y = 1`` if ``g > 0`` else ``0``.

Every draw goes through fgx's
:class:`~fgx.mathing.randoming.RandomGenerator`, so a dataset is reproducible
from its ``rng`` argument. The paper's figures draw the four datasets one after
the other from one generator with seed ``2``, ``n = 500``, ``sigma = 2 pi / 5``
for ``"non_uniform_x2"`` and ``sigma = pi / 2`` for ``"non_uniform_x1"``.
"""

from __future__ import annotations

from math import erf, isfinite, pi, sqrt

import numpy as np
from numpy import ndarray
from pandas import DataFrame

from fgx.mathing.randoming import RandomGenerator, resolve_rng

SCENARIOS: tuple[str, ...] = ("uniform", "non_uniform_x2", "non_uniform_x1", "correlation")
"""Names of the synthetic scenarios of the paper, in the paper's order."""

DOMAIN: tuple[float, float] = (-pi, pi)
"""Domain ``[-pi, pi]`` of both features."""

DEFAULT_N: int = 500
"""Number of instances of every paper dataset."""

DEFAULT_SIGMA: float = 2.0 * pi / 5.0
"""Standard deviation of the truncated normal stated in the paper text."""

DEFAULT_HALF_WIDTH: float = pi / 2.0
"""Half-width of the correlation band stated in the paper text."""

FEATURES: tuple[str, str] = ("x1", "x2")
"""Feature column names of every synthetic dataset."""

MIN_TRUNCATED_MASS: float = 1e-3
"""Smallest share of ``N(0, sigma^2)`` inside :data:`DOMAIN` that ``sample_scenario`` accepts."""

CLASS_NAMES: tuple[str, str] = ("negative", "positive")
"""Class names of the classification model, for the labels ``0`` and ``1``."""


def sample_scenario(
    scenario: str,
    n: int = DEFAULT_N,
    *,
    sigma: float = DEFAULT_SIGMA,
    half_width: float = DEFAULT_HALF_WIDTH,
    rng: RandomGenerator | int | None = None,
) -> DataFrame:
    """Draw the features ``x1`` and ``x2`` of one paper scenario.

    ``x1`` is drawn first and ``x2`` second, so a seed gives the same ``x1``
    column in ``"uniform"``, ``"non_uniform_x2"`` and ``"correlation"``.

    Args:
        scenario: One of :data:`SCENARIOS`.
        n: Number of instances.
        sigma: Standard deviation of the truncated normal (only used by the
            ``"non_uniform_*"`` scenarios). Values are drawn in batches of
            ``n`` and the out-of-range ones are redrawn, never clipped.
        half_width: Half-width of the band around ``x1`` (only used by
            ``"correlation"``).
        rng: Random source: a :class:`~fgx.mathing.randoming.RandomGenerator`,
            an integer seed, or ``None`` for the library default generator.

    Returns:
        Dataframe with the float columns ``x1`` and ``x2``, every value in
        :data:`DOMAIN`.

    Raises:
        ValueError: If ``scenario`` is unknown, ``n`` is not a positive integer,
            ``sigma`` or ``half_width`` is not a positive finite number, or
            ``sigma`` is so large that less than :data:`MIN_TRUNCATED_MASS`
            of the normal falls in :data:`DOMAIN`.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}': choose one of {SCENARIOS}")
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if not (isfinite(sigma) and sigma > 0.0):
        raise ValueError(f"sigma must be positive and finite, got {sigma}")
    if not (isfinite(half_width) and half_width > 0.0):
        raise ValueError(f"half_width must be positive and finite, got {half_width}")
    if scenario.startswith("non_uniform") and erf(pi / (sigma * sqrt(2.0))) < MIN_TRUNCATED_MASS:
        raise ValueError(
            f"sigma={sigma} is too large: almost no draw falls in [-pi, pi]; "
            "use the 'uniform' scenario instead"
        )

    generator = resolve_rng(rng)
    low, high = DOMAIN
    count = int(n)

    if scenario == "non_uniform_x1":
        x1 = _truncated_normal(generator, sigma, count)
    else:
        x1 = generator.uniform(low, high, count)

    if scenario == "non_uniform_x2":
        x2 = _truncated_normal(generator, sigma, count)
    elif scenario == "correlation":
        band_low = np.maximum(low, x1 - half_width)
        band_high = np.minimum(high, x1 + half_width)
        x2 = band_low + (band_high - band_low) * generator.rand(count)
    else:
        x2 = generator.uniform(low, high, count)

    return DataFrame({"x1": np.asarray(x1, dtype=float), "x2": np.asarray(x2, dtype=float)})


def _truncated_normal(generator: RandomGenerator, sigma: float, count: int) -> ndarray:
    """Draw ``count`` values of ``N(0, sigma^2)`` truncated to :data:`DOMAIN`.

    The values are drawn in batches of ``count``; the ones outside the domain
    are dropped and redrawn in the next batch, never clipped. This is the
    order of draws of the paper's figures.
    ``RandomGenerator.truncated_normal`` samples the same distribution with
    other batch sizes, so it gives other points for the same seed.
    """
    low, high = DOMAIN
    values = np.empty(count, dtype=float)
    filled = 0
    while filled < count:
        batch = generator.gaussian(0.0, sigma, count)
        inside = batch[(batch >= low) & (batch <= high)][: count - filled]
        values[filled : filled + inside.size] = inside
        filled += inside.size
    return values


def toy_function(x1: ndarray, x2: ndarray) -> ndarray:
    """Return the toy model ``g(x1, x2) = sin(x1) + x2`` (paper Eq. (4)).

    Args:
        x1: Values of the first feature.
        x2: Values of the second feature, broadcastable with ``x1``.

    Returns:
        Float array ``sin(x1) + x2``.
    """
    return np.asarray(np.sin(np.asarray(x1, dtype=float)) + np.asarray(x2, dtype=float))


def sigmoid(z: ndarray) -> ndarray:
    """Return the logistic sigmoid ``s(z) = 1 / (1 + exp(-z))``.

    Computed without overflow for large ``|z|``.

    Args:
        z: Input values.

    Returns:
        Float array with values in ``[0, 1]``.
    """
    values = np.asarray(z, dtype=float)
    exp_neg_abs = np.exp(-np.abs(values))
    return np.asarray(
        np.where(values >= 0.0, 1.0 / (1.0 + exp_neg_abs), exp_neg_abs / (1.0 + exp_neg_abs))
    )


def toy_regression_model(X: DataFrame | ndarray) -> ndarray:
    """Closed-form regression model ``g`` (paper Eq. (4)) for explanations.

    Pass it as the ``model`` of a
    :class:`~fgx.coring.configuring.basing.RegressionBaseConfiguration` or to
    :class:`~fgx.datasetting.modeling.ClosedFormModelBuilder`.

    Args:
        X: Dataframe with columns ``x1`` and ``x2`` (other columns are
            ignored), or an array whose first two columns are ``x1`` and
            ``x2``.

    Returns:
        Float array of shape ``(n,)``.

    Raises:
        ValueError: If ``X`` does not provide ``x1`` and ``x2``.
    """
    x1, x2 = _feature_columns(X)
    return toy_function(x1, x2)


def toy_classification_model(X: DataFrame | ndarray) -> ndarray:
    """Closed-form probability model ``g_c = s(g)`` (paper Eq. (9)).

    Column ``0`` is the probability of the label ``0`` (``"negative"``) and
    column ``1`` the probability of the label ``1`` (``"positive"``,
    ``g > 0``), so the rows sum to one.

    Args:
        X: Dataframe with columns ``x1`` and ``x2``, or an array whose first
            two columns are ``x1`` and ``x2``.

    Returns:
        Float array of shape ``(n, 2)``: ``[1 - s(g), s(g)]``.

    Raises:
        ValueError: If ``X`` does not provide ``x1`` and ``x2``.
    """
    x1, x2 = _feature_columns(X)
    positive = sigmoid(toy_function(x1, x2))
    return np.column_stack((1.0 - positive, positive))


def toy_labels(X: DataFrame | ndarray) -> ndarray:
    """Return the paper's toy labels ``y = 1`` if ``g(x1, x2) > 0`` else ``0``.

    Args:
        X: Dataframe with columns ``x1`` and ``x2``, or an array whose first
            two columns are ``x1`` and ``x2``.

    Returns:
        Integer array of shape ``(n,)``.

    Raises:
        ValueError: If ``X`` does not provide ``x1`` and ``x2``.
    """
    x1, x2 = _feature_columns(X)
    return (toy_function(x1, x2) > 0.0).astype(int)


def _feature_columns(X: DataFrame | ndarray) -> tuple[ndarray, ndarray]:
    """Return the ``x1`` and ``x2`` columns of a model input.

    Args:
        X: Dataframe with columns ``x1`` and ``x2``, or a two-dimensional
            array whose first two columns are ``x1`` and ``x2``.

    Returns:
        The two columns as float arrays.

    Raises:
        ValueError: If the input lacks the columns.
    """
    if isinstance(X, DataFrame):
        missing = [name for name in FEATURES if name not in X.columns]
        if missing:
            raise ValueError(f"the model input is missing the columns {missing}")
        return X["x1"].to_numpy(dtype=float), X["x2"].to_numpy(dtype=float)
    array = np.asarray(X, dtype=float)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(f"the model input must have at least two columns, got {array.shape}")
    return array[:, 0], array[:, 1]
