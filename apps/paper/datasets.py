"""Datasets of the paper figures: the four toy datasets and the two real splits.

The toy datasets are drawn in the order of the published figures from one
:class:`~fgx.mathing.randoming.RandomGenerator`, so seed ``2`` gives the exact
published point clouds. The real datasets come from the fgx assets and are
split as in the published figures (penguins: stratified by species; bike
sharing: stratified on quantile bins of the target).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy import ndarray
from pandas import DataFrame, Series
from sklearn.model_selection import train_test_split

from apps.paper.settings import (
    BIKES_MODEL_FEATURES,
    BIKES_STRATA,
    BIKES_TEST_SIZE,
    CORR_HALF_WIDTH,
    MAX,
    MIN,
    N_SAMPLES,
    PENGUINS_TEST_SIZE,
    X1_STD,
    X2_STD,
)
from fgx.datasetting import BikeSharingDatasetAsset, PenguinsDatasetAsset
from fgx.datasetting.synthetic_scenarios import sample_scenario
from fgx.mathing.randoming import RandomGenerator, resolve_rng

Split = tuple[DataFrame, DataFrame, Series, Series]
"""``(x_train, x_test, y_train, y_test)``, as ``sklearn.model_selection.train_test_split``."""

ISLANDS: tuple[str, str, str] = ("Biscoe", "Dream", "Torgersen")
"""Penguin islands, sorted. The models see the position of each island (0, 1, 2)."""


def random_state(rng: RandomGenerator | int | None = None) -> int:
    """Return the ``random_state`` of the scikit-learn objects for ``rng``.

    The published figures give the seed itself (``2``) to every split, fold
    and model, so the seed of the generator is reused instead of a seed drawn
    from it.

    Args:
        rng: Random source: a RandomGenerator, an integer seed, or ``None``
            for the library default generator.

    Returns:
        The seed of the resolved generator.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    return resolve_rng(rng).seed


def bounded_normal(std: float, n: int, rng: RandomGenerator | int | None = None) -> ndarray:
    """Draw ``n`` values of ``N(0, std^2)`` truncated to ``[MIN, MAX]``.

    Out-of-range values are redrawn, never clipped. The values are drawn in
    batches of ``n``, as the published figures did, which is why this function
    is used instead of ``RandomGenerator.truncated_normal`` (same distribution,
    different batches, so different points).

    Args:
        std: Standard deviation of the untruncated normal.
        n: Number of values.
        rng: Random source: a RandomGenerator, an integer seed, or ``None``
            for the library default generator.

    Returns:
        Float array of shape ``(n,)`` with every value in ``[MIN, MAX]``.

    Raises:
        ValueError: If ``std`` is not positive or ``n`` is not positive.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    if not std > 0.0:
        raise ValueError(f"std must be positive, got {std}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    generator = resolve_rng(rng)
    values = np.empty(n, dtype=float)
    filled = 0
    while filled < n:
        batch = generator.gaussian(0.0, std, n)
        batch = batch[(batch >= MIN) & (batch <= MAX)]
        take = min(batch.size, n - filled)
        values[filled : filled + take] = batch[:take]
        filled += take
    return values


def toy_datasets(
    n: int = N_SAMPLES, rng: RandomGenerator | int | None = None
) -> dict[str, DataFrame]:
    """Draw the four synthetic datasets of the paper, in the published order.

    The datasets are drawn one after another from the same generator, as the
    published figures did: *Uniform*, *Non-uniform x2*, *Non-uniform x1*,
    *Correlation*. ``fgx.datasetting.synthetic_scenarios.sample_scenario``
    draws *Uniform* and *Correlation* in that order; the two non-uniform
    datasets use :func:`bounded_normal`.

    Args:
        n: Instances of every dataset.
        rng: Random source: a RandomGenerator, an integer seed, or ``None``
            for the library default generator. Seed ``2`` gives the published
            point clouds (with ``n = 500``).

    Returns:
        Mapping of ``"uniform"``, ``"non_uniform_x2"``, ``"non_uniform_x1"``
        and ``"correlation"`` to a dataframe with the columns ``x1`` and ``x2``.

    Raises:
        ValueError: If ``n`` is not positive.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    generator = resolve_rng(rng)
    uniform = sample_scenario("uniform", n, rng=generator)
    non_uniform_x2 = DataFrame(
        {"x1": generator.uniform(MIN, MAX, n), "x2": bounded_normal(X2_STD, n, generator)}
    )
    non_uniform_x1 = DataFrame(
        {"x1": bounded_normal(X1_STD, n, generator), "x2": generator.uniform(MIN, MAX, n)}
    )
    correlation = sample_scenario("correlation", n, half_width=CORR_HALF_WIDTH, rng=generator)
    return {
        "uniform": uniform,
        "non_uniform_x2": non_uniform_x2,
        "non_uniform_x1": non_uniform_x1,
        "correlation": correlation,
    }


def encode_islands(features: DataFrame) -> DataFrame:
    """Return the penguins features with ``island`` as the float position in :data:`ISLANDS`.

    The models of the published figures are trained on this encoding.

    Args:
        features: Penguins features with the ``island`` names.

    Returns:
        A copy with ``island`` replaced by ``0.0``, ``1.0`` or ``2.0``.

    Raises:
        ValueError: If ``features`` has no ``island`` column or an unknown island.
    """
    if "island" not in features.columns:
        raise ValueError("the penguins features have no 'island' column")
    codes = features["island"].map({name: float(code) for code, name in enumerate(ISLANDS)})
    if codes.isna().any():
        unknown = sorted(set(features["island"][codes.isna()].astype(str)))
        raise ValueError(f"unknown islands {unknown}; expected one of {list(ISLANDS)}")
    encoded = features.copy()
    encoded["island"] = codes.astype(float)
    return encoded


def penguins_split(rng: RandomGenerator | int | None = None) -> Split:
    """Split the penguins in a training half and a test half, stratified by species.

    Args:
        rng: Random source of the split (see :func:`random_state`). Seed ``2``
            gives the published split.

    Returns:
        ``(x_train, x_test, y_train, y_test)``. The features keep the
        ``island`` names; the test part has a fresh ``0..n-1`` index.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    asset = PenguinsDatasetAsset()
    return _split(
        asset.feature_dataframe(),
        asset.target_series(),
        test_size=PENGUINS_TEST_SIZE,
        stratify=asset.target_series(),
        seed=random_state(rng),
    )


def bikes_split(rng: RandomGenerator | int | None = None) -> Split:
    """Split the bike-sharing days in two thirds for training and one third for testing.

    The features are the model inputs of the published figures
    (:data:`~apps.paper.settings.BIKES_MODEL_FEATURES`) as floats. The split
    is shuffled (the rows are in date order) and stratified on
    :data:`~apps.paper.settings.BIKES_STRATA` quantile bins of the target
    ``cnt``, so both parts cover the same range of rentals.

    Args:
        rng: Random source of the split (see :func:`random_state`). Seed ``2``
            gives the published split.

    Returns:
        ``(x_train, x_test, y_train, y_test)``; the test part has a fresh
        ``0..n-1`` index.

    Raises:
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    asset = BikeSharingDatasetAsset()
    features = asset.feature_dataframe()[list(BIKES_MODEL_FEATURES)].astype(float)
    target = asset.target_series()
    strata = pd.qcut(target, q=BIKES_STRATA, labels=False, duplicates="drop")
    return _split(
        features, target, test_size=BIKES_TEST_SIZE, stratify=strata, seed=random_state(rng)
    )


def _split(
    features: DataFrame, target: Series, *, test_size: float, stratify: Series, seed: int
) -> Split:
    """Return a shuffled, stratified split with a fresh index on the test part."""
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, shuffle=True, stratify=stratify, random_state=seed
    )
    return (
        x_train,
        x_test.reset_index(drop=True),
        y_train,
        y_test.reset_index(drop=True),
    )
