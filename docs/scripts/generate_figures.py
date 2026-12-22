"""Render the images of the documentation into ``docs/images/``.

Each figure repeats the code of the page that shows it, with fixed seeds, so the
images match what readers get when they run the examples. Run it from the
repository root after a change that affects a figure::

    python docs/scripts/generate_figures.py            # every figure
    python docs/scripts/generate_figures.py techniques # only some figures

The script also checks that every image a page links to exists.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ExplanationConfiguration  # noqa: E402
from fgx.coring.configuring.basing import (  # noqa: E402
    BaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
from fgx.coring.configuring.localiting import default_localities  # noqa: E402
from fgx.datasetting import (  # noqa: E402
    BikeSharingDatasetAsset,
    DatasetPipeline,
    PenguinsDatasetAsset,
    SklearnModelBuilder,
    SyntheticRegressionDatasetAsset,
)
from fgx.datasetting.synthetic_scenarios import SCENARIOS, toy_regression_model  # noqa: E402
from fgx.explaining import ExplanationGridPlot  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
IMAGES = DOCS / "images"
DPI = 100
_IMAGE_LINK = re.compile(r"!\[[^\]]*\]\((?P<target>[^)\s]+\.(?:png|svg|jpg|gif))\)")
# The model inputs of the paper's bike-sharing figures (Molnar's features).
_PAPER_BIKE_SHARING_FEATURES = [
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workday",
    "weather",
    "temp",
    "hum",
    "windspeed",
    "days_since_2011",
]


def _bike_sharing_base() -> BaseConfiguration:
    """Return the model and rows of the bike-sharing examples (random forest, seed 0)."""
    builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
    pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
    return pipeline.base_configuration()


def _penguins_base() -> BaseConfiguration:
    """Return the model and rows of the penguins examples (random forest, seed 0)."""
    builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
    pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
    return pipeline.base_configuration()


def _toy_base(scenario: str = "correlation") -> BaseConfiguration:
    """Return the toy model on one synthetic dataset (seed 0)."""
    data = SyntheticRegressionDatasetAsset(scenario, rng=0).feature_dataframe()
    return RegressionBaseConfiguration(toy_regression_model, data)


def example_bike_sharing() -> ExplanationGridPlot:
    """README and home pages: the paper's bike-sharing figure with an m-PDP row.

    The paper's features, test split and month grid, with the default random
    forest instead of the paper's hyperparameter search.
    """
    builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
    dataset = BikeSharingDatasetAsset(features=_PAPER_BIKE_SHARING_FEATURES)
    pipeline = DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()
    month = NumericalFeatureConfiguration("mnth", np.arange(1, 13, dtype=float))
    points = ("raw", {"size": 12.0, "alpha": 0.4})
    return ExplanationGridPlot.from_default(
        pipeline.base_configuration("test"),
        ["temp", "hum", month],
        cyclic_features={"mnth": 12},
        techniques=[
            [points, "ICE", "PDP"],
            [points, "m-ICE", "m-PDP"],
            [points, "l-PDP-std", "l-PDP"],
        ],
        distribution_pdf=True,
        feature_bins={"mnth": 12},
        grid_size=120,
        shared_y="all",
        legend_cell=None,
        width=12.0,
        height=8.8,
        axis_font_size=13,
        axis_labels={
            "raw + ICE + PDP": "PDP",
            "raw + m-ICE + m-PDP": "m-PDP",
            "raw + l-PDP-std + l-PDP": "l-PDP ± std",
        },
        feature_ticks={"mnth": {2: "Feb", 5: "May", 8: "Aug", 11: "Nov"}},
    )


def quickstart_regression() -> ExplanationGridPlot:
    """Quickstart: the default grid on the bike-sharing data."""
    return ExplanationGridPlot.from_default(
        _bike_sharing_base(), ["temp", "hum", "mnth"], cyclic_features={"mnth": 12}
    )


def quickstart_classification() -> ExplanationGridPlot:
    """Quickstart: stacked class probabilities on the penguins data."""
    features = ["bill_length_mm", "flipper_length_mm", "island"]
    return ExplanationGridPlot.from_default(
        _penguins_base(), features, techniques=["PDP-class", "l-PDP-class"]
    )


def techniques() -> ExplanationGridPlot:
    """Techniques: rows of regression techniques on the correlated toy data."""
    techniques: list[Any] = [
        "raw",
        ["ICE", "PDP"],
        ["m-ICE", "m-PDP"],
        ["l-PDP-std", "l-PDP"],
        [("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"],
    ]
    titles = ["raw", "ICE + PDP", "m-ICE + m-PDP", "l-PDP-std + l-PDP", "raw + PDP + m-PDP + l-PDP"]
    return ExplanationGridPlot.from_default(
        _toy_base(),
        "x1",
        techniques=techniques,
        rows="feature",
        cols="technique",
        column_titles=titles,
    )


def feature_types_categorical() -> ExplanationGridPlot:
    """Feature types: text and integer-coded categories of the bike-sharing data."""
    return ExplanationGridPlot.from_default(
        _bike_sharing_base(),
        ["season", "yr"],
        techniques=[["ICE", "PDP"], ["l-ICE", "l-PDP"]],
        categorical_features=["yr"],
    )


def kernels_bandwidth() -> ExplanationGridPlot:
    """Kernels: l-PDP with a quarter, one and four times the Silverman width."""
    data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
    base = RegressionBaseConfiguration(toy_regression_model, data)
    x1 = NumericalFeatureConfiguration.from_default(data, "x1")
    contexts = {}
    for label, factor in (("h / 4", 0.25), ("h (Silverman)", 1.0), ("4 h", 4.0)):
        localities = default_localities(data, [x1], bandwidth_factor=factor)
        contexts[label] = ExplanationContext(ExplanationConfiguration(base, [x1], localities))
    return ExplanationGridPlot(
        contexts, techniques=[["l-PDP-std", "l-PDP"]], cols="dataset", column_titles=list(contexts)
    )


def classification_penguins() -> ExplanationGridPlot:
    """Classification: class densities, PDP-class and l-PDP-class on the penguins data."""
    return ExplanationGridPlot.from_default(
        _penguins_base(),
        ["bill_length_mm", "flipper_length_mm", "island"],
        techniques=["class-dist", "PDP-class", "l-PDP-class"],
        shared_y=False,
    )


def plotting_synthetic() -> ExplanationGridPlot:
    """Plotting: the four synthetic datasets of the paper in columns."""
    bases = {scenario: _toy_base(scenario) for scenario in SCENARIOS}
    return ExplanationGridPlot.from_default(
        bases,
        "x1",
        techniques=["raw", ["ICE", "PDP"], ["l-PDP-std", "l-PDP"]],
        cols="dataset",
        column_titles=["Uniform", "Non-uniform $x_2$", "Non-uniform $x_1$", "Correlation"],
        panel_labels=True,
        axis_labels={"x1": "$x_1$"},
        distribution_reliability=True,
        distribution_shared_y=True,
    )


FIGURES: dict[str, Callable[[], ExplanationGridPlot]] = {
    "example_bike_sharing": example_bike_sharing,
    "quickstart_regression": quickstart_regression,
    "quickstart_classification": quickstart_classification,
    "techniques": techniques,
    "feature_types_categorical": feature_types_categorical,
    "kernels_bandwidth": kernels_bandwidth,
    "classification_penguins": classification_penguins,
    "plotting_synthetic": plotting_synthetic,
}


def render(name: str) -> Path:
    """Render one figure and return its path.

    The PNG metadata leaves out the matplotlib version, so the files only change
    when the figure changes.
    """
    plot = FIGURES[name]()
    path = IMAGES / f"{name}.png"
    figure = plot.figure
    figure.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(figure)
    return path


def missing_images() -> list[str]:
    """Return the page links to images that do not exist, as ``page: image``."""
    missing: list[str] = []
    for page in sorted(DOCS.rglob("*.md")):
        for match in _IMAGE_LINK.finditer(page.read_text(encoding="utf-8")):
            if "://" not in match["target"] and not (page.parent / match["target"]).is_file():
                missing.append(f"{page.relative_to(ROOT)}: {match['target']}")
    return missing


def main() -> int:
    """Render the requested figures and check the image links."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("names", nargs="*", help=f"figures to render: {', '.join(FIGURES)}")
    arguments = parser.parse_args()
    unknown = sorted(set(arguments.names) - set(FIGURES))
    if unknown:
        parser.error(f"unknown figure(s) {unknown}; choose from {list(FIGURES)}")

    IMAGES.mkdir(parents=True, exist_ok=True)
    failed = False
    for name in arguments.names or FIGURES:
        try:
            path = render(name)
        except Exception as error:  # report every figure, keep going
            failed = True
            print(f"FAILED {name}: {type(error).__name__}: {error}")
        else:
            print(f"wrote {path.relative_to(ROOT)}")

    for link in missing_images():
        failed = True
        print(f"MISSING {link}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
