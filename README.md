# fgx

[![CI](https://github.com/jparisu/fgx/actions/workflows/ci.yml/badge.svg)](https://github.com/jparisu/fgx/actions/workflows/ci.yml)
[![Docs](https://readthedocs.org/projects/fgx/badge/?version=latest)](https://fgx.readthedocs.io/en/latest/)
[![codecov](https://codecov.io/gh/jparisu/fgx/branch/main/graph/badge.svg)](https://codecov.io/gh/jparisu/fgx)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)

**Distribution-aware feature response explanations for any machine learning model.**

📖 [Documentation](https://fgx.readthedocs.io) · 🧪 [Try it in your browser](https://jparisu.github.io/fgx/experiments/)

fgx shows how a model's prediction responds to a feature.
Besides the classic partial dependence plot (PDP) and ICE curves, it implements the
**local partial dependence plot (l-PDP)**: a kernel-weighted PDP that only averages
realistic data points. It works with correlated features,
shows how spread out the predictions are, and marks the regions that have little data.

![PDP, m-PDP and l-PDP for three features of the bike-sharing data](docs/images/example_bike_sharing.png)

## Install

```bash
pip install "git+https://github.com/jparisu/fgx.git"
```

This installs the core library with the matplotlib backend; it needs Python 3.12 or later.
For the interactive plotly backend, use `pip install "fgx[plotly] @ git+https://github.com/jparisu/fgx.git"`.

## Example

```python
import numpy as np

import fgx

features = [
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
dataset = fgx.BikeSharingDatasetAsset(features=features)
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()

month = fgx.NumericalFeatureConfiguration("mnth", np.arange(1, 13, dtype=float))  # whole months
base = pipeline.base_configuration("test")

points = ("raw", {"size": 12.0, "alpha": 0.4})  # the test rows, under the curves
plot = fgx.ExplanationGridPlot.from_default(
    base,
    ["temp", "hum", month],
    cyclic_features={"mnth": 12},  # December and January are one month apart
    techniques=[
        [points, "ICE", "PDP"],
        [points, "m-ICE", "m-PDP"],
        [points, "l-PDP-std", "l-PDP"],
    ],
    distribution_pdf=True,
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
plot.save("bike_sharing.png")
```

This trains a random forest on the bundled bike-sharing data and draws the figure above
(saved as `bike_sharing.png`): one column per feature, with the test rows as grey points.
The rows are PDP over its ICE curves, m-PDP over its m-ICE curves,
and l-PDP with one and two standard deviations;
the bottom row is the data distribution with its kernel density estimate.
To explain your own fitted model, pass its prediction function and your DataFrame `X`
(for a classifier, `predict_proba` and `ClassificationBaseConfiguration`):

```python
base = fgx.RegressionBaseConfiguration(model.predict, X)
fgx.ExplanationGridPlot.from_default(base, ["feature_a", "feature_b"]).save("my_model.png")
```

For a classifier, line techniques such as PDP draw one class: by default the second of two
(the positive class), the first of more, or the one `class_selector` picks. The row label names it.

One cell on its own is a `Canvas`. Save it, or draw it in your own matplotlib axes or plotly subplot:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
fgx.Canvas.from_default(base, "feature_a", ["l-ICE", "l-PDP"]).draw(ax)
```

**Command line (work in progress):** `fgx plot --dataset penguins` trains, explains and saves the figure in one command
(`--csv FILE --target COLUMN` for your own data); `fgx datasets` lists the bundled datasets.

**Reproduce the paper:** the notebook `resources/lpdp_paper_experiments.ipynb`
draws the eleven figures of the paper.

## Highlights

- **Techniques:** PDP, ICE, binned m-PDP and the kernel-based l-PDP with weighted ICE lines,
  standard-deviation bands and a reliability measure.
- **Any model:** anything that maps a DataFrame to predictions, for regression or classification.
- **Feature types:** numerical, categorical (text included) and cyclic features such as months.
- **Reproducible:** every random step takes a seed; `fgx.set_seed(0)` fixes the defaults.
- **Two backends:** static matplotlib figures, or interactive plotly figures with `fgx[plotly]`.
- **No install needed to try it:** the [web app](https://jparisu.github.io/fgx/experiments/) runs fgx in your browser,
  on a bundled dataset or your own CSV file.

## Links

- Documentation: <https://fgx.readthedocs.io>
- Web app: <https://jparisu.github.io/fgx/experiments/>
- How fgx is built (developer pages): <https://jparisu.github.io/fgx/devs/>
- Method and paper equations: <https://fgx.readthedocs.io/en/latest/method/>
- Command line: <https://fgx.readthedocs.io/en/latest/cli/>
- Reproducing the paper: <https://fgx.readthedocs.io/en/latest/paper/>
- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)
- Dataset credits: [DATASETS.md](DATASETS.md)

## Citation

fgx implements the method of this paper. If you use fgx, please cite it:

> Paris-Uhryn, J., Martínez-Muñoz, G. and Alaíz, C. M. (2026).
> *Distribution-Aware Feature Response Explanations*. Manuscript submitted for publication.
<!-- Add the journal, DOI and link here when the paper is published, and update CITATION.cff. -->

[CITATION.cff](CITATION.cff) has the same reference in machine-readable form.

## AI disclosure

Claude (Anthropic), through the Claude Code agent, was the main developer of the code,
tests and documentation of this repository, working under the direction of the authors.
The method, the design of the library and the review of its code are the work of the authors.

## License

fgx is released under the [MIT License](LICENSE).
The bundled datasets keep their own licenses; see [DATASETS.md](DATASETS.md).
