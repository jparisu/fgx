"""Integration tests: the paper reproduction scripts in ``apps/paper`` (fast mode).

The figures are built with ``fast=True`` (small samples, coarse grids, fixed
model hyperparameters) so the whole module runs in a few seconds; the full
reproduction is ``python apps/paper/reproduce.py``. The fast figures still use
the published settings that fgx's defaults no longer give (the Silverman
constant ``1.06``, the ``hum`` bins and the relative ``K`` line), so their tests
check that the scripts pin them.
"""

from __future__ import annotations

import inspect
import math
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# ``apps`` is not installed with fgx: import it from the repository root.
_REPOSITORY = Path(__file__).resolve().parents[2]
if str(_REPOSITORY) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY))

from apps.paper import figures, reproduce  # noqa: E402
from apps.paper.datasets import (  # noqa: E402
    ISLANDS,
    bikes_split,
    bounded_normal,
    encode_islands,
    penguins_split,
    random_state,
    toy_datasets,
)
from apps.paper.figures import (  # noqa: E402
    FIGURES,
    lpdp,
    make_figure,
    penguins,
    toy_classifier,
)
from apps.paper.models import (  # noqa: E402
    bikes_predictor,
    fit_bikes_model,
    fit_penguins_model,
    penguins_predictor,
)
from apps.paper.settings import (  # noqa: E402
    BIKES_FEATURES,
    BIKES_HUM_BINS,
    FIGURE_NAMES,
    N_SAMPLES,
    PUBLISHED_BANDWIDTH_FACTOR,
    RELIABILITY_UNITS,
    SEED,
)
from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
from fgx.explaining import ExplanationGridPlot  # noqa: E402
from fgx.mathing.localiting.marginalizing import BinLimits  # noqa: E402
from fgx.mathing.randoming import RandomGenerator  # noqa: E402
from fgx.visualizing import MatplotlibCanvas  # noqa: E402

FigureBuild = tuple[Figure, ExplanationGridPlot, dict[str, Any]]
"""A drawn paper figure, its grid plot and the arguments its function built the plot with."""


def _notebook_toy_datasets(n: int, seed: int) -> list[pd.DataFrame]:
    """Draw the toy datasets exactly as the notebook of the published figures did."""
    low, high = -math.pi, math.pi
    rng = np.random.default_rng(seed)

    def bounded_normal_numpy(std: float) -> np.ndarray:
        values = np.empty(n)
        filled = 0
        while filled < n:
            batch = rng.normal(0.0, std, n)
            batch = batch[(batch >= low) & (batch <= high)]
            take = min(len(batch), n - filled)
            values[filled : filled + take] = batch[:take]
            filled += take
        return values

    uniform = pd.DataFrame({"x1": rng.uniform(low, high, n), "x2": rng.uniform(low, high, n)})
    x2_normal = pd.DataFrame(
        {"x1": rng.uniform(low, high, n), "x2": bounded_normal_numpy((high - low) / 5)}
    )
    x1_normal = pd.DataFrame(
        {"x1": bounded_normal_numpy((high - low) / 4), "x2": rng.uniform(low, high, n)}
    )
    x1 = rng.uniform(low, high, n)
    band_low = np.maximum(low, x1 - (high - low) / 4)
    band_high = np.minimum(high, x1 + (high - low) / 4)
    correlation = pd.DataFrame({"x1": x1, "x2": rng.uniform(band_low, band_high)})
    return [uniform, x2_normal, x1_normal, correlation]


@pytest.fixture(scope="module")
def penguins_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """The published penguins split."""
    return penguins_split(rng=SEED)


@pytest.fixture(scope="module")
def bikes_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """The published bike-sharing split."""
    return bikes_split(rng=SEED)


@pytest.fixture(scope="module")
def fast_builds() -> Iterator[dict[str, FigureBuild]]:
    """Draw every paper figure once in fast mode, keeping its grid plot and arguments."""
    with pytest.MonkeyPatch.context() as patch:
        builds = {name: _draw_recording_the_grid(name, patch) for name in FIGURE_NAMES}
    yield builds
    for figure, _, _ in builds.values():
        plt.close(figure)


def _draw_recording_the_grid(name: str, patch: pytest.MonkeyPatch) -> FigureBuild:
    """Draw a fast paper figure and return it with its grid plot and arguments."""
    signature = inspect.signature(ExplanationGridPlot)
    calls: list[tuple[ExplanationGridPlot, dict[str, Any]]] = []

    def record(*args: Any, **kwargs: Any) -> ExplanationGridPlot:
        plot = ExplanationGridPlot(*args, **kwargs)
        calls.append((plot, dict(signature.bind(*args, **kwargs).arguments)))
        return plot

    patch.setattr(figures, "ExplanationGridPlot", record)
    figure = make_figure(name, fast=True, rng=SEED)
    ((plot, arguments),) = calls
    return figure, plot, arguments


def _contexts(arguments: dict[str, Any]) -> list[ExplanationContext]:
    """Return the explanation context of every column dataset of a grid plot."""
    source = arguments["source"]
    return list(source.values()) if isinstance(source, Mapping) else [source]


def _column_values(arguments: dict[str, Any], column: int, feature: str) -> np.ndarray:
    """Return the values of ``feature`` in the dataset drawn in a grid column."""
    contexts = _contexts(arguments)
    context = contexts[column] if len(contexts) > 1 else contexts[0]
    return np.asarray(context.configuration_context.base_configuration.dataset[feature], float)


def _distribution_axes(plot: ExplanationGridPlot, column: int) -> Axes:
    """Return the matplotlib axes of a distribution cell."""
    canvas = plot.panel().distribution_cell(column)
    assert isinstance(canvas, MatplotlibCanvas)
    return canvas.ax()


def _published_bin_count(values: np.ndarray) -> int:
    """Return the histogram bins of the published figures: ``round(range / h)``, ``h`` with 1.06."""
    width = float(1.06 * values.std(ddof=1) * values.size ** (-1.0 / 5.0))
    return round(float(np.ptp(values)) / width)


def _default_bin_count(values: np.ndarray) -> int:
    """Return the histogram bins fgx draws by default (Silverman's exact constant)."""
    return len(BinLimits.from_silverman_bins(values.reshape(-1, 1)).limits[0]) - 1


# ----------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------


def test_toy_datasets_reproduce_the_published_point_clouds() -> None:
    datasets = toy_datasets(500, rng=SEED)

    expected = _notebook_toy_datasets(500, SEED)
    for drawn, published in zip(datasets.values(), expected, strict=True):
        np.testing.assert_array_equal(drawn.to_numpy(), published.to_numpy())


def test_toy_datasets_have_the_paper_distributions() -> None:
    datasets = toy_datasets(400, rng=RandomGenerator(7))

    assert list(datasets) == ["uniform", "non_uniform_x2", "non_uniform_x1", "correlation"]
    for frame in datasets.values():
        assert frame.shape == (400, 2)
        assert frame.to_numpy().min() >= -math.pi
        assert frame.to_numpy().max() <= math.pi
    correlation = datasets["correlation"]
    assert (correlation["x2"] - correlation["x1"]).abs().max() <= math.pi / 2
    assert datasets["non_uniform_x2"]["x2"].std() < datasets["uniform"]["x2"].std()


def test_toy_datasets_with_a_single_instance() -> None:
    datasets = toy_datasets(1, rng=0)

    assert all(frame.shape == (1, 2) for frame in datasets.values())


def test_toy_datasets_reject_an_invalid_rng() -> None:
    with pytest.raises(TypeError):
        toy_datasets(10, rng="seed")  # type: ignore[arg-type]


def test_bounded_normal_stays_in_the_domain_and_is_reproducible() -> None:
    first = bounded_normal(2.0, 300, rng=3)
    second = bounded_normal(2.0, 300, rng=3)

    np.testing.assert_array_equal(first, second)
    assert first.min() >= -math.pi
    assert first.max() <= math.pi


def test_bounded_normal_redraws_out_of_range_values_in_batches() -> None:
    values = bounded_normal(4.0, 200, rng=RandomGenerator(1))

    assert values.shape == (200,)
    assert np.all(np.abs(values) <= math.pi)
    assert values.std() > 1.0


def test_bounded_normal_with_a_narrow_spread_keeps_every_draw() -> None:
    values = bounded_normal(0.01, 50, rng=RandomGenerator(5))

    np.testing.assert_array_equal(values, RandomGenerator(5).gaussian(0.0, 0.01, 50))


def test_bounded_normal_rejects_a_non_positive_std() -> None:
    with pytest.raises(ValueError, match="std"):
        bounded_normal(0.0, 10, rng=0)


def test_random_state_of_an_integer_seed() -> None:
    assert random_state(SEED) == SEED


def test_random_state_of_a_generator() -> None:
    assert random_state(RandomGenerator(11)) == 11


def test_random_state_of_the_default_generator() -> None:
    # tests/conftest.py seeds the library default generator with 42.
    assert random_state(None) == 42


def test_random_state_rejects_an_invalid_rng() -> None:
    with pytest.raises(TypeError):
        random_state(2.5)  # type: ignore[arg-type]


def test_encode_islands_uses_the_sorted_island_positions() -> None:
    features = pd.DataFrame({"island": ["Torgersen", "Biscoe", "Dream"], "bill": [1.0, 2.0, 3.0]})

    encoded = encode_islands(features)

    assert encoded["island"].tolist() == [2.0, 0.0, 1.0]
    assert features["island"].tolist() == ["Torgersen", "Biscoe", "Dream"]
    assert ISLANDS == ("Biscoe", "Dream", "Torgersen")


def test_encode_islands_keeps_the_other_columns(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    test_features = penguins_data[1]

    encoded = encode_islands(test_features)

    assert pd.api.types.is_float_dtype(encoded["island"])
    pd.testing.assert_frame_equal(
        encoded.drop(columns="island"), test_features.drop(columns="island")
    )


def test_encode_islands_of_no_rows() -> None:
    encoded = encode_islands(pd.DataFrame({"island": pd.Series([], dtype=str)}))

    assert encoded.empty


def test_encode_islands_rejects_an_unknown_island() -> None:
    with pytest.raises(ValueError, match="Atlantis"):
        encode_islands(pd.DataFrame({"island": ["Dream", "Atlantis"]}))


def test_penguins_split_has_the_published_sizes(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    x_train, x_test, y_train, y_test = penguins_data

    assert (len(x_train), len(x_test), len(y_train), len(y_test)) == (171, 171, 171, 171)
    assert all(isinstance(island, str) for island in x_test["island"])
    assert list(x_test.index) == list(range(171))


def test_penguins_split_is_stratified_by_species(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    _, _, y_train, y_test = penguins_data

    train = y_train.value_counts().sort_index()
    test = y_test.value_counts().sort_index()
    assert (train - test).abs().max() <= 1


def test_penguins_split_depends_on_the_seed() -> None:
    other = penguins_split(rng=RandomGenerator(3))[1]

    assert len(other) == 171
    assert not other.equals(penguins_split(rng=SEED)[1])


def test_penguins_split_rejects_an_invalid_rng() -> None:
    with pytest.raises(TypeError):
        penguins_split(rng="2")  # type: ignore[arg-type]


def test_bikes_split_has_the_published_sizes_and_inputs(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    x_train, x_test, _, y_test = bikes_data

    assert (len(x_train), len(x_test), len(y_test)) == (485, 243, 243)
    assert list(x_test.columns) == ["temp", "hum", "windspeed", "yr", "mnth"]
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in x_test.dtypes)


def test_bikes_split_covers_the_same_rentals_in_both_parts(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    _, _, y_train, y_test = bikes_data

    assert abs(y_train.median() - y_test.median()) < 0.05 * y_train.median()


def test_bikes_split_depends_on_the_seed() -> None:
    other = bikes_split(rng=RandomGenerator(3))[1]

    assert len(other) == 243
    assert not other.equals(bikes_split(rng=SEED)[1])


def test_bikes_split_rejects_an_invalid_rng() -> None:
    with pytest.raises(TypeError):
        bikes_split(rng=True)


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------


def test_fast_penguins_forest_is_the_published_model(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    # Fast mode fixes the hyperparameters the grid search selects.
    model, report = fit_penguins_model("random_forest", penguins_data, fast=True, rng=SEED)

    assert report["test_accuracy"] == pytest.approx(0.9942, abs=1e-4)
    assert report["cv_score"] is None
    assert list(model.classes_) == ["Adelie", "Chinstrap", "Gentoo"]


def test_penguins_knn_reports_its_cross_validated_accuracy(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    _, report = fit_penguins_model("knn", penguins_data, rng=SEED)

    assert report["cv_score"] == pytest.approx(0.9825, abs=1e-3)
    assert report["test_accuracy"] == pytest.approx(1.0)


def test_fast_penguins_mlp_trains_without_cross_validation(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, report = fit_penguins_model("mlp", penguins_data, fast=True, rng=SEED)

    assert set(report) == {"cv_score", "test_accuracy"}
    assert model.predict_proba(encode_islands(penguins_data[1])).shape == (171, 3)


def test_penguins_model_rejects_an_unknown_kind(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    with pytest.raises(ValueError, match="model kind"):
        fit_penguins_model("svm", penguins_data, fast=True, rng=SEED)


def test_fast_bikes_forest_is_the_published_model(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    _, report = fit_bikes_model("random_forest", bikes_data, fast=True, rng=SEED)

    assert report["test_r2"] == pytest.approx(0.8216, abs=1e-4)
    assert report["cv_score"] is None


def test_bikes_knn_reports_its_cross_validated_r2(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    _, report = fit_bikes_model("knn", bikes_data, rng=SEED)

    assert report["cv_score"] == pytest.approx(0.8162, abs=1e-3)
    assert report["test_r2"] == pytest.approx(0.7806, abs=1e-3)


def test_fast_bikes_mlp_trains_without_cross_validation(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    _, report = fit_bikes_model("mlp", bikes_data, fast=True, rng=SEED)

    assert report["cv_score"] is None
    assert -1.0 < report["test_r2"] <= 1.0


def test_bikes_model_rejects_an_unknown_kind(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    with pytest.raises(ValueError, match="model kind"):
        fit_bikes_model("svm", bikes_data, fast=True, rng=SEED)


def test_penguins_predictor_takes_island_names(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, _ = fit_penguins_model("knn", penguins_data, fast=True, rng=SEED)
    predict = penguins_predictor(model)

    probabilities = predict(penguins_data[1])

    assert probabilities.shape == (171, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_penguins_predictor_takes_an_array_in_column_order(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, _ = fit_penguins_model("knn", penguins_data, fast=True, rng=SEED)
    predict = penguins_predictor(model)
    features = penguins_data[1]

    np.testing.assert_allclose(predict(features.to_numpy()), predict(features))


def test_penguins_predictor_of_a_single_penguin(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, _ = fit_penguins_model("knn", penguins_data, fast=True, rng=SEED)

    assert penguins_predictor(model)(penguins_data[1].iloc[:1]).shape == (1, 3)


def test_penguins_predictor_rejects_an_unknown_island(
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, _ = fit_penguins_model("knn", penguins_data, fast=True, rng=SEED)
    features = penguins_data[1].iloc[:2].copy()
    features["island"] = "Atlantis"

    with pytest.raises(ValueError, match="Atlantis"):
        penguins_predictor(model)(features)


def test_bikes_predictor_ignores_extra_columns(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, _ = fit_bikes_model("knn", bikes_data, fast=True, rng=SEED)
    features = bikes_data[1].assign(extra=1.0)

    np.testing.assert_allclose(bikes_predictor(model)(features), model.predict(bikes_data[1]))


def test_bikes_predictor_takes_an_array_in_column_order(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, _ = fit_bikes_model("knn", bikes_data, fast=True, rng=SEED)
    predict = bikes_predictor(model)

    np.testing.assert_allclose(predict(bikes_data[1].to_numpy()), predict(bikes_data[1]))


def test_bikes_predictor_of_a_single_day(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, _ = fit_bikes_model("knn", bikes_data, fast=True, rng=SEED)

    assert bikes_predictor(model)(bikes_data[1].iloc[:1]).shape == (1,)


def test_bikes_predictor_rejects_a_missing_column(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    model, _ = fit_bikes_model("knn", bikes_data, fast=True, rng=SEED)

    with pytest.raises(KeyError):
        bikes_predictor(model)(bikes_data[1].drop(columns="mnth"))


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------


def test_toy_classifier_puts_the_positive_class_first() -> None:
    probabilities = toy_classifier(pd.DataFrame({"x1": [0.0, 0.0], "x2": [3.0, -3.0]}))

    assert probabilities.shape == (2, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[0, 0] > 0.5 > probabilities[1, 0]


def test_toy_classifier_takes_an_array() -> None:
    probabilities = toy_classifier(np.array([[math.pi / 2, 0.0]]))

    np.testing.assert_allclose(probabilities[0, 0], 1.0 / (1.0 + math.exp(-1.0)))


def test_toy_classifier_at_the_class_boundary() -> None:
    probabilities = toy_classifier(pd.DataFrame({"x1": [0.0], "x2": [0.0]}))

    np.testing.assert_allclose(probabilities, [[0.5, 0.5]])


def test_toy_classifier_rejects_a_missing_feature() -> None:
    with pytest.raises(ValueError, match="x2"):
        toy_classifier(pd.DataFrame({"x1": [0.0]}))


@pytest.mark.parametrize("name", FIGURE_NAMES)
def test_every_paper_figure_in_fast_mode(name: str, fast_builds: dict[str, FigureBuild]) -> None:
    figure, plot, _ = fast_builds[name]

    assert isinstance(figure, Figure)
    assert figure is plot.figure
    assert len(figure.get_axes()) >= 4


def test_fast_toy_figure_is_saved(tmp_path: Path) -> None:
    figure = lpdp(tmp_path, fast=True, rng=SEED)

    assert (tmp_path / "lpdp.png").stat().st_size > 0
    # Toy figures show no axis numbers, like the paper.
    assert all(len(axes.get_xticks()) == 0 for axes in figure.get_axes())
    plt.close(figure)


def test_fast_real_data_figure_is_saved_in_a_new_directory(tmp_path: Path) -> None:
    figure = penguins(tmp_path / "nested", fast=True, rng=SEED)

    assert (tmp_path / "nested" / "penguins.png").stat().st_size > 0
    assert sum(axes.get_legend() is not None for axes in figure.get_axes()) == 1
    plt.close(figure)


def test_figure_without_output_dir_is_not_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    figure = make_figure("all", fast=True, rng=SEED)

    assert list(tmp_path.iterdir()) == []
    plt.close(figure)


def test_every_paper_figure_has_a_function() -> None:
    assert tuple(FIGURES) == FIGURE_NAMES
    assert len(FIGURE_NAMES) == 11


def test_make_figure_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown figure"):
        make_figure("bikes_svm", fast=True)


# ----------------------------------------------------------------------
# Published settings that fgx's defaults no longer give
# ----------------------------------------------------------------------


def test_published_bandwidth_factor_restores_the_rounded_silverman_constant() -> None:
    exact = (4.0 / 3.0) ** (1.0 / 5.0)

    assert exact * PUBLISHED_BANDWIDTH_FACTOR == pytest.approx(1.06, rel=1e-12)
    assert 1.0 < PUBLISHED_BANDWIDTH_FACTOR < 1.001


@pytest.mark.parametrize("name", FIGURE_NAMES)
def test_every_figure_builds_its_kernels_with_the_published_factor(
    name: str, fast_builds: dict[str, FigureBuild]
) -> None:
    _, _, arguments = fast_builds[name]

    # The grid builds the configuration of every feature the scripts leave to it.
    assert arguments["bandwidth_factor"] == PUBLISHED_BANDWIDTH_FACTOR
    configured = [
        configuration
        for context in _contexts(arguments)
        for configuration in context.configuration_context.feature_configurations
        if isinstance(configuration, NumericalFeatureConfiguration)
    ]
    assert all(item.bandwidth_factor == PUBLISHED_BANDWIDTH_FACTOR for item in configured)


@pytest.mark.parametrize(
    ("name", "column", "feature"),
    [("lpdp", 0, "x1"), ("all", 2, "x1"), ("bikes_all", 0, "temp"), ("bikes_knn", 1, "hum")],
)
def test_kde_line_has_the_published_silverman_width(
    name: str, column: int, feature: str, fast_builds: dict[str, FigureBuild]
) -> None:
    _, plot, arguments = fast_builds[name]
    data = _column_values(arguments, column, feature)
    width = 1.06 * data.std(ddof=1) * data.size ** (-1.0 / 5.0)

    (line,) = _distribution_axes(plot, column).lines
    x = np.asarray(line.get_xdata(), dtype=float)
    gaussians = np.exp(-0.5 * ((x[:, None] - data[None, :]) / width) ** 2)
    expected = gaussians.mean(axis=1) / (width * math.sqrt(2.0 * math.pi))
    np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float), expected, rtol=1e-9)


@pytest.mark.parametrize("name", ["bikes_all", "bikes_mlp", "bikes_knn"])
def test_bikes_hum_histogram_has_the_published_bins(
    name: str, fast_builds: dict[str, FigureBuild]
) -> None:
    _, plot, arguments = fast_builds[name]

    assert arguments["feature_bins"]["hum"] == BIKES_HUM_BINS == 13
    assert len(_distribution_axes(plot, BIKES_FEATURES.index("hum")).patches) == 13


def test_bikes_hum_bins_are_the_published_rule_not_the_default(
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    hum = bikes_data[1]["hum"].to_numpy(dtype=float)

    assert _published_bin_count(hum) == BIKES_HUM_BINS
    assert _default_bin_count(hum) == BIKES_HUM_BINS + 1


@pytest.mark.parametrize(
    ("dataset", "feature"),
    [
        ("uniform", "x1"),
        ("non_uniform_x2", "x1"),
        ("non_uniform_x1", "x1"),
        ("correlation", "x1"),
        ("penguins", "bill_length_mm"),
        ("penguins", "flipper_length_mm"),
        ("bikes", "temp"),
    ],
)
def test_every_other_histogram_keeps_the_published_bins_by_default(
    dataset: str,
    feature: str,
    penguins_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
    bikes_data: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> None:
    # The toy rows cover the m-PDP bins too: they are the histogram bins of x1.
    frames = {"penguins": penguins_data[1], "bikes": bikes_data[1]}
    frame = frames[dataset] if dataset in frames else toy_datasets(N_SAMPLES, rng=SEED)[dataset]
    values = frame[feature].to_numpy(dtype=float)

    assert _default_bin_count(values) == _published_bin_count(values)


@pytest.mark.parametrize(
    "name", ["classification_nonuniform", "penguins", "penguins_mlp", "penguins_knn"]
)
def test_k_line_is_drawn_relative_as_published(
    name: str, fast_builds: dict[str, FigureBuild]
) -> None:
    _, plot, arguments = fast_builds[name]
    axes = _distribution_axes(plot, 0)
    tallest = max(bar.get_height() for bar in axes.patches if isinstance(bar, Rectangle))

    assert arguments["reliability_units"] == RELIABILITY_UNITS == "relative"
    (line,) = axes.lines
    assert float(np.nanmax(np.asarray(line.get_ydata(), dtype=float))) == pytest.approx(tallest)


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------


def test_reproduce_writes_the_requested_figures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = reproduce.main(
        ["--output-dir", str(tmp_path), "--figures", "uniform_pdp", "bikes_knn", "--fast"]
    )

    assert code == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bikes_knn.png", "uniform_pdp.png"]
    assert "total" in capsys.readouterr().out


def test_reproduce_defaults_to_every_figure_and_the_published_seed() -> None:
    args = reproduce.build_parser().parse_args([])

    assert args.figures == list(FIGURE_NAMES)
    assert args.seed == SEED
    assert args.fast is False
    assert args.output_dir == "paper_figures"


def test_reproduce_parses_a_seed_and_the_fast_flag() -> None:
    args = reproduce.build_parser().parse_args(["--seed", "5", "--fast", "--figures", "all"])

    assert (args.seed, args.fast, args.figures) == (5, True, ["all"])


def test_reproduce_rejects_an_unknown_figure() -> None:
    with pytest.raises(SystemExit):
        reproduce.build_parser().parse_args(["--figures", "bikes_svm"])
