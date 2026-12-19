# Reproducing the paper

Every figure of the paper *Distribution-Aware Feature Response Explanations*
comes from the scripts in [`apps/paper/`][apps-paper], which use the public fgx API.
One command draws the eleven figures.

## Run it

From a clone of the repository, install fgx with the pinned versions of
[`apps/paper/requirements.txt`][requirements] (Python 3.12 or later) and run the script:

```bash
git clone https://github.com/jparisu/fgx.git
cd fgx
pip install -e . -r apps/paper/requirements.txt
python apps/paper/reproduce.py --output-dir paper_figures
```

`make paper-figures` runs the same command.
It writes one PNG file per figure, with the file names of the paper, to `paper_figures/`,
and prints the time of each figure
and the selected hyperparameters and scores of every model.
The whole run takes about 20 seconds on a 16-core machine
(about 2 minutes of CPU time; the Random Forest grid searches use every core).
`--fast` takes about 6 seconds.

| Option | Effect |
|--------|--------|
| `--output-dir DIR` | Directory of the PNG files (default `paper_figures`). It is created if needed. |
| `--figures NAME ...` | Draw only these figures, e.g. `--figures lpdp penguins`. |
| `--fast` | A preview in a few seconds: smaller samples, coarser grids, fixed model hyperparameters instead of the grid search. Not the published figures. |
| `--seed N` | Seed of every random draw (default `2`, the published figures). |

From Python, start the session at the repository root (`apps/` is not installed with fgx).
Each figure function saves `<name>.png` when given a directory and returns the matplotlib figure:

<!-- skip-check -->
```python
from apps.paper.figures import lpdp, make_figure

figure = lpdp("paper_figures", rng=2)
figure = make_figure("penguins", "paper_figures", rng=2)
```

The notebook [`tests/manual/lpdp_paper_experiments.ipynb`][notebook] does the same
and shows a reproduced figure next to the published one.

## Figures and functions

The functions live in [`apps/paper/figures.py`][figures].

| Paper figure | File | Function | Content |
|--------------|------|----------|---------|
| Figure 1 (`fig:toy:uniform`) | `uniform_pdp.png` | `uniform_pdp` | Raw data, PDP/ICE and m-PDP/m-ICE on the uniform toy dataset |
| Figure 2 (`fig:toy:non_uniform`) | `non_uniform_pdp.png` | `non_uniform_pdp` | The same rows on the three non-uniform toy datasets |
| Figure 3 (`fig:toy:lpdp`) | `lpdp.png` | `lpdp` | l-PDP/l-ICE and the l-PDP bands on the non-uniform datasets |
| Figure 4 (`fig:toy:all`) | `all.png` | `all_techniques` | PDP, m-PDP and l-PDP together |
| Figure 5 (`fig:toy:class`) | `classification_nonuniform.png` | `classification_nonuniform` | PDP and l-PDP of the toy classifier |
| Figure 6 (`fig:bikes`) | `bikes_all.png` | `bikes_all` | Bike sharing, Random Forest |
| Figure 7 (`fig:penguins`) | `penguins.png` | `penguins` | Penguins, Random Forest |
| Figure 8 (`fig:bikes:mlp`) | `bikes_mlp.png` | `bikes_mlp` | Bike sharing, multilayer perceptron |
| Figure 9 (`fig:bikes:knn`) | `bikes_knn.png` | `bikes_knn` | Bike sharing, k-nearest neighbors |
| Figure 10 (`fig:penguins:mlp`) | `penguins_mlp.png` | `penguins_mlp` | Penguins, multilayer perceptron |
| Figure 11 (`fig:penguins:knn`) | `penguins_knn.png` | `penguins_knn` | Penguins, k-nearest neighbors |

The other modules hold the pieces:
[`settings.py`][settings] every value,
[`datasets.py`][datasets] the toy datasets and the train-test splits,
[`models.py`][models] the models and their grid searches,
and [`reproduce.py`][reproduce] the command line.

## The values of the published figures

The scripts use the exact values that made the published figures:
seed 2, the sample sizes, grids, histogram bins, fonts and sizes,
the train-test splits, the hyperparameter grids and the cross-validation folds.
They are constants in [`settings.py`][settings].
Where the text of the paper states another value, the scripts keep the value of the figures,
and the comment of that constant says so.

The four toy datasets are drawn one after another from one
[`RandomGenerator`][fgx.mathing.randoming.RandomGenerator.RandomGenerator] seeded with 2,
so they are the published point clouds, point by point.
The splits, folds and models use `random_state=2`,
and the grid searches select the published hyperparameters and test scores
(bike sharing: 50 trees of depth 10, \(R^2 = 0.822\); penguins: 20 trees of depth 4, accuracy 0.994).

The published PNG files are kept in [`tests/manual/paper_figures/`][published].
With the versions of [`apps/paper/requirements.txt`][requirements]
(Python 3.14 on Linux x86_64, matplotlib 3.11.2, scikit-learn 1.10.0, NumPy 2.5.5),
the scripts redraw all eleven of them pixel for pixel.
Other versions, mostly of matplotlib and scikit-learn, can change some pixels.
Two defaults of fgx have changed since the figures were drawn,
Silverman's constant and the units of the normalization factor,
so [`settings.py`][settings] pins three published choices without changing the library:
`PUBLISHED_BANDWIDTH_FACTOR` gives every l-PDP kernel, and so the density line of the bottom row,
Silverman's rounded constant 1.06 instead of the exact \((4/3)^{1/5} \approx 1.0592\) of fgx;
`BIKES_HUM_BINS` keeps the 13 bins of the `hum` histogram, which the exact constant rounds up to 14;
and `RELIABILITY_UNITS` draws the normalization factor \(\mathcal{K}_{\mathbf{x}_S}\) of the bottom row
relative to its peak, at the height of the tallest bar, where fgx draws it in the units of the bars.

[apps-paper]: https://github.com/jparisu/fgx/tree/main/apps/paper
[figures]: https://github.com/jparisu/fgx/blob/main/apps/paper/figures.py
[settings]: https://github.com/jparisu/fgx/blob/main/apps/paper/settings.py
[datasets]: https://github.com/jparisu/fgx/blob/main/apps/paper/datasets.py
[models]: https://github.com/jparisu/fgx/blob/main/apps/paper/models.py
[reproduce]: https://github.com/jparisu/fgx/blob/main/apps/paper/reproduce.py
[requirements]: https://github.com/jparisu/fgx/blob/main/apps/paper/requirements.txt
[notebook]: https://github.com/jparisu/fgx/blob/main/tests/manual/lpdp_paper_experiments.ipynb
[published]: https://github.com/jparisu/fgx/tree/main/tests/manual/paper_figures
