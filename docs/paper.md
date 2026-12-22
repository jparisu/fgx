# Reproducing the paper

The notebook [`resources/lpdp_paper_experiments.ipynb`][notebook] draws every figure of the paper
*Distribution-Aware Feature Response Explanations* with fgx.
Each figure is shown below its cell and saved as `paper_figures/<name>.png`,
with the file name the paper uses.

## Run it

From a clone of the repository, install fgx with the versions of
[`resources/paper_requirements.txt`][requirements] (Python 3.12 or later) and Jupyter:

```bash
git clone https://github.com/jparisu/fgx.git
cd fgx
pip install -e . -r resources/paper_requirements.txt jupyterlab
jupyter lab resources/lpdp_paper_experiments.ipynb
```

Then run all the cells. The figures are written to `resources/paper_figures/`.
The whole run takes about half a minute on a 16-core machine:
the hyperparameter searches use every core (`N_JOBS` in the constants cell).

## What the notebook contains

The first cell holds the imports and the second one every setting:
the seed, the sample sizes, the grids, the search spaces of the models and the figure layout.
Then each dataset has one cell that builds it, followed by one cell per figure.

| Paper figure | File | Dataset | Content |
|--------------|------|---------|---------|
| Figure 1 | `uniform_pdp.png` | Toy | Raw data, PDP/ICE and m-PDP/m-ICE on the uniform dataset |
| Figure 2 | `non_uniform_pdp.png` | Toy | The same rows on the three non-uniform datasets |
| Figure 3 | `lpdp.png` | Toy | l-PDP/l-ICE and the l-PDP bands |
| Figure 4 | `all.png` | Toy | PDP, m-PDP and l-PDP together |
| Figure 5 | `classification_nonuniform.png` | Toy classification | PDP-class and l-PDP-class |
| Figure 6 | `bikes_all.png` | Bike sharing | Random forest |
| Figure 7 | `penguins.png` | Penguins | Random forest |
| Figure 8 | `bikes_mlp.png` | Bike sharing | Multilayer perceptron |
| Figure 9 | `bikes_knn.png` | Bike sharing | k-nearest neighbors |
| Figure 10 | `penguins_mlp.png` | Penguins | Multilayer perceptron |
| Figure 11 | `penguins_knn.png` | Penguins | k-nearest neighbors |

## Settings

**Toy datasets.** The four datasets are drawn one after another from one
[`RandomGenerator`][fgx.mathing.randoming.RandomGenerator.RandomGenerator] seeded with `SEED`,
with `sample_scenario` of `fgx.datasetting.synthetic_scenarios`.
They are the point clouds of the figures.

**Real datasets.** The bike-sharing models predict the daily rentals from the
11 weather and calendar features of Molnar's book (`BikeSharingDatasetAsset(features=...)`);
the penguins models predict the species from the five features of `PenguinsDatasetAsset`.
[`DatasetPipeline`][fgx.datasetting.DatasetPipeline.DatasetPipeline]
keeps 2/3 of the bike-sharing rows and 1/2 of the penguins (stratified by species) for training,
and the rest for testing.
`SklearnModelBuilder.from_preset(..., search=grid, cv=5)` picks the hyperparameters
by a shuffled 5-fold cross-validated grid search on the training part,
then refits the best model on it.
The bike-sharing random forest reads the text categories as they are
(`categorical_encoding="native"`: scikit-learn splits on them itself).
The penguins random forest reads `island` as integer codes (`categorical_encoding="ordinal"`):
scikit-learn forests split natively on categories only for regression and two classes,
and there are three species.
The MLP and kNN models one-hot encode the text categories.
Each cell prints the chosen hyperparameters, the cross-validated score and the test score.
The explanations use the test part.

**Two choices differ from the fgx defaults.**
`BANDWIDTH_FACTOR` gives every l-PDP kernel, and the density line of the bottom row,
Silverman's rounded constant 1.06 instead of the exact \((4/3)^{1/5} \approx 1.0592\) of fgx.
`RELIABILITY_UNITS = "relative"` draws the normalization factor \(\mathcal{K}_{\mathbf{x}_S}\)
of the bottom row relative to its peak, at the height of the tallest bar.

**Pinned environment.** The PNG files in [`resources/paper_figures/`][figures]
were drawn with the versions of [`paper_requirements.txt`][requirements]
(Python 3.14 on Linux x86_64, matplotlib 3.11.2, scikit-learn 1.10.0, NumPy 2.5.5).
With them, the notebook redraws all eleven files pixel for pixel.
Other versions, mostly of matplotlib and scikit-learn,
can change some pixels or the hyperparameters a search picks.
The test `tests/integration/test_paper_notebook.py` checks the layout of the notebook
and redraws the five toy figures.

[notebook]: https://github.com/jparisu/fgx/blob/main/resources/lpdp_paper_experiments.ipynb
[requirements]: https://github.com/jparisu/fgx/blob/main/resources/paper_requirements.txt
[figures]: https://github.com/jparisu/fgx/tree/main/resources/paper_figures
