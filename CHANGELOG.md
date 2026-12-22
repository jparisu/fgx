# Changelog

All notable changes to fgx are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `ExplanationSummary1D` (also `fgx.ExplanationSummary1D`): the summary of an explanation with one studied
  feature, as the curves a figure draws (`pdp_curve`, `ice_curves`, `band`, `normalization_factor`,
  `reliability`, `feature_values`, `feature_kind`). It reads the studied feature from the explanation.
- `fgx.explaining.layering`: layers, the pieces of an explanation panel. A `Layer` reads an `ExplanationContext`
  and draws one piece on a panel: `PointsLayer`, `IceLayer`, `MeanLayer`, `BandLayer`, `ClassStackLayer`,
  `ClassDensityLayer`, `ClassDistributionLayer` and `DistributionLayer`. Its look is a dict of params, e.g.
  `IceLayer("kernel", {"alpha": 0.3})`; an unknown param is an error. `LayerRegistry` names one layer of one
  locality per name: `PDP` / `m-PDP` / `l-PDP` (the mean), `ICE` / `m-ICE` / `l-ICE` (the ICE curves),
  `PDP-std` / `m-PDP-std` / `l-PDP-std` (the spread band), `raw`, `PDP-class`, `l-PDP-class`, `class-dist`,
  `class-violin`, `class-box` and `distribution`; the previous aliases stay as names.
- `fgx.Canvas` (`fgx.explaining.canvasing`): one explanation figure of one feature, from a context (or
  `Canvas.from_default(base, feature, techniques)`) and a list of techniques drawn in order, e.g.
  `["l-ICE", "l-PDP"]`. It draws on a new figure (`figure`, `save`, `to_bytes`, `show`, with `backend=`) or on a
  figure of your own (`draw` on matplotlib axes, or on a plotly figure and its `row`, `col`). Its `context()`
  gives the explanations. `ExplanationGridPlot.canvas(row, col)` returns the canvas of a cell.
- `Panel` methods that draw and set the axes on either backend (`draw`, `set_x_ticks`, `set_x_limits`,
  `hide_ticks`, `hide_y_ticks`, `add_headroom`, `add_color_legend`, `close`, `backend_figure`), and
  `MatplotlibPanelGrid` / `PlotlyPanelGrid`, the grids the figure builders return, with the figure decorations
  (`share_distribution_y`, `gather_legend`, `resize_legends`, `set_panel_labels`, `set_column_titles`).
  `PlotlyFigureBuilder.merge_cell` copies a figure into a cell of a subplot figure.
- `WeightedWidthLine` and `WeightedOpacityLine` also take one width or weight per point (a segment takes the
  mean of its two points).
- `DeltaLocality(tolerance, value)`: `value` (default `1.0`, in `[0, 1]`) is the locality of two points equal
  within the tolerance.
- `FGXplanation.for_grid_point(index)`: the explanation of one study-grid point, the ICE predictions and locality
  weights of every row at that value (an integer for one studied feature, a tuple of positions for several).
- `DefaultRandomGenerator` (`fgx.mathing.randoming`): the library-wide default generator, now a
  `GenericSingleton`. `get_default_rng()`, `set_seed` and `rng=None` use it, as before.

### Changed

- Breaking: `ExplanationSummary` moved from `fgx.coring.summarizing` to `fgx.explaining.summarizing`, together
  with `Curve`, `ICEBundle`, `Band` and `FeatureKind`; `fgx.coring.summarizing` is removed. `ExplanationSummary`
  now works with any number of studied features and returns `HyperPlane`s over them: `pdp()`, `ice()`,
  `ice_weights()`, `band()` (lower and upper), `normalization_factor()` and `reliability()`. It no longer takes a
  `study_feature` argument. For the previous one-feature curves, use
  `ExplanationSummary1D(explanation, class_selector, feature_kind)`.
- Breaking: `fgx.validating`, `fgx.applying` and `fgx.commanding` are now private work in progress, renamed
  `fgx._validating`, `fgx._applying` and `fgx._commanding`. Their API may change or go away without notice.
  `fgx.run_application` and `fgx.ApplicationConfiguration` are no longer exported from `fgx`; import them
  from `fgx._applying`. The `fgx` command line, `fgx-trim-borders`, `python -m fgx` and the web app work as
  before; the command line is documented as work in progress.
- Breaking: `fgx.explaining` is split by job: `summarizing` (numbers), `layering` (pieces of a panel),
  `canvasing` (one figure) and `gridding` (`ExplanationGridPlot`). The techniques (`PDPTechnique`,
  `LocalPDPTechnique`, `MarginalPDPTechnique`, `LocalStdTechnique`, `ExpectationTechnique`,
  `ComparisonTechnique`, `RawDataTechnique`, the class techniques), `TechniqueRegistry`, `RenderRequest`,
  `SummarySource`, the grid binding classes and `FeatureDistributionBox` are removed; use the layers and
  `LayerRegistry`.
- Breaking: a technique name is one layer. `"PDP"`, `"m-PDP"` and `"l-PDP"` draw only the mean, and
  `"l-PDP-std"` only the band; `"all"` (`"comparison"`) is removed. `ExplanationGridPlot` takes rows of
  techniques, each drawn in one cell, and a technique alone is a row of one. The previous looks:
  `"PDP"` is `["ICE", "PDP"]` (the same for m- and l-), `"l-PDP-std"` is `["l-PDP-std", "l-PDP"]`, `"all"` is
  `[("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"]`, and `show_points` is a `("raw", {"size": 12.0,
  "alpha": 0.4})` first in the row. The default rows are `[["ICE", "PDP"], ["l-ICE", "l-PDP"], ["m-ICE",
  "m-PDP"]]`. A row label is its names joined with `" + "` (`axis_labels` maps it). Params lost their prefix:
  `ice_alpha` is the `alpha` of an ICE layer, `line_color` the `color` of a mean layer, `band_mode` the `mode`
  of a band layer, and so on.
- Breaking: `fgx.visualizing` `Canvas`, `MatplotlibCanvas` and `PlotlyCanvas` are renamed `Panel`,
  `MatplotlibPanel` and `PlotlyPanel` (module `elementing.paneling`), and the render methods take `panel`.
  `PanelGrid.canvas()` is `PanelGrid.figure_panel()`.
- Breaking: `fgx.visualizing.plotting` is removed. `LinePlot`, `ScatterPlot`, `MultiLinePlot`, `BandPlot`,
  `DistributionPlot`, `FilledLinePlot` and `WeightedLinePlot` only wrapped elements: use `Line`, `Scatter`, a
  `Collection`, `Area`, `Histogram`, `AreaUnderCurve` with `Line`, `WeightedWidthLine` /
  `WeightedOpacityLine`. `LineCloudPlot`, `RugPlot` and `GroupedDistributionPlot` are now the elements
  `LineCloud`, `Rug` and `GroupedDistribution`.
- Breaking: the 3D ridgeline (`FeatureDistributionSurfacePlot`, `FeatureDistributionSurface` and
  `fgx.visualizing.surfacing`) is private work in progress: `fgx.explaining._surfacing` and
  `fgx.visualizing._surfacing`. `fgx.FeatureDistributionSurfacePlot` is no longer exported.
- Breaking: `GenericSingleton` is a base class. A class that inherits from it is a singleton: every call
  `A()` returns the same instance, built without arguments. `A.get_instance()` is the same call and
  `A.reset_instance()` discards the instance. It no longer wraps a `GenericRegistry` (`GenericSingleton(str)` and
  `reset()` are gone); for a shared registry, inherit from both `GenericRegistry` and `GenericSingleton`.
- Breaking: `ColorRegistry` is a class (a `GenericRegistry` and a `GenericSingleton`). `ColorRegistry()` returns
  the shared registry as before; `ColorRegistry.reset()` is now `ColorRegistry.reset_instance()`.
- Breaking: `PredictionHyperPlane` moved from `fgx.coring.configuring.PredictionHyperPlane` to
  `fgx.coring.PredictionHyperPlane`.

### Removed

- Breaking: `FGXplanation.distributions`. The 3D ridgeline builds its own weighted KDEs from
  `FGXplanation.for_grid_point`.

## [1.0.0] - 2026-12-18

First public release, companion of the paper *Distribution-Aware Feature Response Explanations*.
It contains breaking changes with respect to 0.5.0; they are listed below.

### Added

- Top-level API: the main classes and functions are importable from `fgx`
  (for example `fgx.ExplanationGridPlot`, `fgx.DatasetPipeline`, `fgx.set_seed`); they load on first use.
- `fgx.applying`: one runner (`fgx.run_application` with `fgx.ApplicationConfiguration`) behind the command line
  and the web app: it trains a model preset, explains it and returns the figure, the score, notes, the data credit
  and an equivalent standalone Python script. `fgx.applying.json_api` is its JSON interface.
- `fgx` command line: `fgx plot` (bundled dataset or CSV file to PNG, SVG, PDF or HTML, `--print-code`),
  `fgx datasets` (with credits), `fgx trim-borders` and `python -m fgx`.
- Site on GitHub Pages: a landing page (`web/`) that links two parts, each of which also works alone.
  Experiments (`apps/experiments/`, at `/experiments/`) is the web app: it runs fgx in the browser with
  Pyodide on a bundled dataset or an uploaded CSV file. Devs (`devs/documentation/`, at `/devs/`) are the
  developer pages: one page per module, class and function module, generated from the code (docstrings,
  public API, imports), an interactive graph of the whole project, the class and sequence diagrams, the
  path from data to figure, and how to set up, test and ship a change.
- `examples/`: runnable examples that mirror `src/` (`<Class>__example.py` and `<package>__example.py`, one
  per class, function module or package), and the data of the interactive figures of the
  developer pages, computed with fgx (`<package>__figures.py`). `make examples` runs them; CI and the GitHub
  Pages build run them too, so a broken example fails the build.
- Paper notebook: `resources/lpdp_paper_experiments.ipynb` draws the eleven figures of the paper, one cell
  per dataset and per figure, after an imports cell and a constants cell. The bike-sharing and penguins models
  pick their hyperparameters by 5-fold cross-validation on the training split (2/3 and 1/2) and are explained on
  the test split. `resources/paper_requirements.txt` pins the environment that drew the PNG files in
  `resources/paper_figures/`. See "Reproducing the paper" in the docs.
- Localities are part of the configuration of an explanation:
  `ExplanationConfiguration(base, features, localities)` takes a mapping of name to `LocalityConfiguration`
  (a `Locality` and the studied features it compares, in order) and, without one, builds the three defaults of
  `default_localities` (`"uniform"`, `"marginal"`, `"kernel"`). `LocalityConfiguration` builds the usual ones:
  `from_uniform`, `from_marginal`, `from_kernel` (any kernel class, a custom one included, with the Silverman width,
  `bandwidth_factor`, cyclic `periods` and the categorical `smoothing`), `from_covariance` (one kernel with the full
  covariance of numerical features) and `from_product`.
- `ProductLocality`: the product of localities over blocks of the point, and `Locality.dimension`.
- `ExplanationGridPlot.from_default(base, features, ...)` builds one explanation context per feature and dataset
  with `cyclic_features`, `categorical_features` with the observed categories, `categorical_smoothing`,
  `grid_size`, `kernel` (a kernel class), `bandwidth_factor` and per-feature `localities`;
  `FeatureDistributionSurfacePlot.from_default(base, feature, ...)` does the same for one feature.
- `ExplanationGridPlot`: `panel_labels`, `column_titles`, `legend_cell`, `reliability_units`, `to_bytes()`,
  `figure` and `close()`.
  `reliability_units` (`"auto"`, `"count"` or `"relative"`) sets the units of the normalization-factor line;
  `close()` frees the matplotlib figure when saving many plots in a loop (also on `FeatureDistributionSurfacePlot`).
  `feature_limits`, `show_ticks=False`, `panel_label_font_size` and `shared_y="all"` (one y range for every
  main cell) style the axes for publication figures.
- For a classifier, the row of a technique that draws one class names it, as in `PDP: P(yes)`;
  custom techniques opt in with `Technique.draws_one_class()`.
- DataFrames with non-text column labels, such as `pd.DataFrame(array)`, work everywhere: the columns are named
  `"0"`, `"1"`, ... and the integer labels are accepted too.
- Cyclic features (a kernel on the shortest distance around the period) and categorical features
  (the Aitchison-Aitken kernel). Text columns work end to end.
- `ExplanationSummary.normalization_factor()`: the absolute normalization factor `K` of the paper.
- Datasets: credits and licenses in every asset (`METADATA`, `DATASETS.md`), the paper's synthetic datasets
  (`SyntheticRegressionDatasetAsset`, `SyntheticClassificationDatasetAsset`), a dataset catalog
  (`load_dataset`, `dataset_names`, `dataset_metadata`). `BikeSharingDatasetAsset(features=...)` keeps a subset
  of the features. `apps/rebuild_bike_sharing.py` rebuilds the bundled bike-sharing file from the UCI original.
- `DatasetPipeline`: seeded train/test split (stratified for classifiers, random with a warning when a class has
  a single row), missing-value handling (infinite values count as missing), scoring.
  `SklearnModelBuilder.from_preset` with random forest, gradient boosting, kNN, MLP and linear presets;
  text columns are one-hot encoded inside the model, or coded as integers with
  `categorical_encoding="ordinal"` (`category_order` sets the codes). `search=` runs a cross-validated grid search
  (`cv`, `scoring`, `n_jobs`), and `best_params()` and `cv_score()` report it.
- `synthetic_scenarios.sample_scenario` draws the toy datasets of the paper; drawn in the paper's order from one
  generator with seed 2, they are the point clouds of its figures.
- Reproducibility: `RandomGenerator` wraps NumPy's PCG64 generator, with `set_seed`, `get_default_rng`,
  `resolve_rng`, `truncated_normal` (redraws, never clips) and `derive_seed`.
- `Panel.to_bytes()` and suffix-based `Panel.save()` on both backends. Saving the same figure twice gives the
  same bytes in PNG, SVG and PDF (matplotlib) and HTML (plotly).
- A warning when the model returns NaN or infinite predictions.
- Tests that check every paper equation against an independent NumPy formula.
- Documentation on Read the Docs: quickstart, user guide, method page linking each equation to its code and tests,
  API reference. Every code example in the docs is run in CI.
- CI: lint, format, complexity and docstring rules, strict typing, spelling, tests on Linux, macOS and Windows with
  Python 3.11 to 3.14, an install without optional extras, coverage (85 % minimum), docs, a wheel install check,
  web app tests and a release workflow.
- MIT license, code of conduct, security policy, contribution guide, issue and pull request templates, citation file.
  The wheel declares the licenses of the bundled data (`MIT AND CC-BY-4.0 AND CC0-1.0`) and ships `DATASETS.md`.

### Changed

Every change in this section is breaking with respect to 0.5.0.

- `ConfigurationContext` is `ExplanationConfiguration`, and it holds the localities.
  `ExplanationContext(configuration)` computes and keeps the predictions (`predictions()`) and the weights of each
  locality (`weights(name)`); its attribute is `configuration`. `LocalityContext`, `PredictionContext` and
  `register` are gone: localities are given in the configuration.
- `FGXplanation(predictions, weights)`: the locality weights are `weights` (they were `localities`).
- Feature configurations hold only the studied values: `period`, `kernel`, `bandwidth_factor` and `KERNELS` left
  `NumericalFeatureConfiguration`, `smoothing` left `CategoricalFeatureConfiguration`, and
  `NumericalFeatureConfiguration.from_default` lost `locality`. They are options of the localities.
- `ExplanationGridPlot(contexts, ...)` takes one context per feature (a list, or `{label: contexts}` for several
  datasets), each studying exactly that feature; the options that built contexts moved to `from_default`, and
  pre-generated `FGXplanation` objects are no longer accepted. `FeatureDistributionSurfacePlot(context, ...)`
  takes the context of its feature.
- Kernel names (`"gaussian"`, `"epanechnikov"`, ...) are only used by the command line and the web app
  (`fgx.applying.KERNELS`); the library takes kernel classes.
- The l-PDP kernel is evaluated on the studied features only, as in the paper (`K_HS(x_S, x_S^(i))`).
  Custom localities must have one dimension per studied feature (one per plotted feature in `ExplanationGridPlot`),
  not one per dataset column.
- The default kernel is the paper's normalized Gaussian with Silverman's bandwidth for `|S|` features;
  `silverman_bandwidth` and `Bandwidth.from_silverman` use the `|S|`-dependent rule.
  With several studied features it is a product of one kernel per feature for every kernel:
  the Epanechnikov, triangular and uniform kernels are no longer radial there (the Gaussian is unchanged).
- l-PDP and m-PDP are `NaN` (a gap in the plot) where no instance supports a value, instead of the PDP value.
- Numerical features use 100 evenly spaced grid values by default (it was about 10 Silverman bin midpoints),
  so m-PDP is visible and curves are smooth.
- Categorical features (declared or text) study their observed categories with the Aitchison-Aitken kernel
  (`lambda = 0.1` by default) and are drawn at positions `0..gamma-1` with category labels.
- `RandomGenerator` uses NumPy's PCG64: the same seed gives different numbers than 0.5,
  and multi-value methods return NumPy arrays.
- plotly and kaleido are optional (the `plotly` extra: plotly>=6.1, kaleido>=1.0, which needs a local Chrome for
  static images); matplotlib is the default backend. Plotly lines are grouped into at most 16 traces.
- `ExplanationGridPlot` draws a single legend in the top-right cell by default (`legend_cell="auto"`);
  `legend_cell=None` keeps one legend per cell.
- The bundled CSV files moved into the package and load after `pip install`.
  `BikeSharingDatasetAsset()` drops the columns that leak the target (`casual`, `registered`, `cnt_2d_bfr`)
  and the identifier and date columns; `raw=True` returns the file unchanged.
- `ToyRegressionDatasetAsset` and `ToyClassificationDatasetAsset` take `rng` instead of `seed`.
- `ExplanationGridPlot` validates its arguments at construction (unknown technique, feature, backend or layout).
- `l-PDP-class` follows the paper by default: the per-class stack is one unit tall (Eq. 8;
  `scale_by_reliability=True` restores the reliability-scaled stack), and categorical violins are weighted
  by the Aitchison-Aitken kernel (`categorical_weighted=True`).
- `Report.save` writes a pickle-free format; old reports need `Report.load(path, allow_pickle=True)`.
- Stricter inputs: a technique parameter the technique does not use, a dataset with repeated column names and a
  classifier that returns labels instead of probabilities now raise a clear error instead of misbehaving.
- `FGXplanation.distributions()` returns `None` at grid points no row supports (`K = 0`) instead of raising.
- `show()` uses `matplotlib.pyplot.show()`, so a script keeps the window open.
- Python 3.11 or later; scipy is a declared dependency; PyYAML is no longer required.
- The license changed from Apache-2.0 to MIT.

### Fixed

- A constant column anywhere in the data no longer widens the l-PDP bandwidth of the other features
  or turns m-PDP into PDP.
- The localities of the contexts passed to `ExplanationGridPlot` are no longer ignored.
- l-ICE lines under a cyclic kernel no longer join separate segments.
- Text columns no longer crash the explanation.
- Locality weights are vectorized (no Python loop per grid point), and predictions are not recomputed per cell.
  Grid predictions are stored as one array per class, so large explanations are much faster and lighter.
- A NaN prediction blanks the PDP, m-PDP and l-PDP values only where its row has weight, not the whole curve.

### Removed

- The top-level `apps` package from the wheel; the command line lives in `fgx.commanding`
  (`apps/fgx_cli.py` and `apps/trim_white_borders.py` are gone). `apps/` keeps runnable scripts only.
- The validation suite app: `apps/run_validation.py`, its notebook `apps/notebooks/validation_suite_example.ipynb`
  and `resources/validation_suite_example.md`. The `fgx.validating` module stays.
- `resources/run_script.py`: `make install` puts the checkout on the path. `resources/` now holds the paper
  notebook only.

## 0.5.0 - 2026-07-02

First versioned state of the code; it includes the scope first planned as 0.4.0.

### Added

- `fgx.mathing.localiting.kerneling.DegeneratedKernel`: the (renamed) base kernel class for local-PDP weighting, which is not required to integrate to 1; the concrete `GaussianKernel`, `EpanechnikovKernel`, `UniformKernel`, and `TriangularKernel` now derive from it
- `fgx.mathing.localiting.kerneling.Kernel`: an abstract subclass of `DegeneratedKernel` that normalizes the kernel to integrate to 1 (a proper density), plus the concrete `NormalizedGaussianKernel` for kernel density estimation
- `KDEDistribution.sample` now samples from the smoothed Gaussian kernel density (weighted-bootstrap center plus bandwidth-covariance noise) instead of only bootstrapping stored rows; non-Gaussian kernels keep the documented bootstrap fallback
- Initial project scaffold generated from the template
- `fgx.coring` package with `ConfigurationContext`, `PredictionContext`, `LocalityContext`, `FGXplanation`, and `ExplanationContext` for end-to-end explanation orchestration
- `fgx.coring.configuring` package with `basing` and `featuring` helpers for model, dataset, and study-feature configuration
- `fgx.datasetting` package with reusable dataset assets, model builders, and a dataset-to-pipeline workflow for feeding `ConfigurationContext` and `ExplanationContext`
- `fgx.utilizing` package with `GenericRegistry` and `GenericSingleton` utility abstractions for typed registries and singleton-managed registry access
- `fgx.validating` package with validation configuration suites, report generation, and report querying utilities for explanation reliability studies
- `fgx.visualizing` package with `Color` and `ColorRegistry` for named colors, palette sampling, and RGBA conversions
- `fgx.mathing.localiting` package with `Locality`, `UniformLocality`, and `DeltaLocality`
- `fgx.mathing.localiting.kerneling` package with `Bandwidth`, `Kernel`, and Gaussian, Epanechnikov, Uniform, and Triangular kernels
- `fgx.mathing.localiting.marginalizing` package with `MarginalLocality`, `DimensionIndependence`, and `Limits`
- `fgx.mathing.localiting.silverman_bandwidth` helper and `fgx.mathing.localiting.marginalizing.BinLimits` for reusable Silverman-aligned bin construction
- `fgx.mathing.randoming` package with `RandomGenerator` for seeded random operations, sampling helpers, and reproducible distributions
- `fgx.mathing.distributing` package with the abstract `Distribution` contract and the `parametrizing` subpackage for Gaussian, Uniform, and Exponential distributions
- `fgx.mathing.distributing.sampling` package with histogram- and kernel-based empirical distributions, including weighted variants
- `fgx.mathing.dataholding` package with `Grid` (ordered N-dimensional axis arrays with integer or named keys) and `HyperPlane` (values defined at every grid point, with a `from_function` factory)
- bike-sharing and validation-suite example resources under `resources/`, plus a datasetting walkthrough in the docs

### Changed

- Bumped version to `0.5.0`
- Added type-stub dependencies (`pandas-stubs`, `scipy-stubs`, `types-tqdm`, `types-PyYAML`) to the `dev` and `lint` extras so local `mypy` matches the pre-commit configuration
- Added `tqdm` and `types-tqdm` to the pre-commit `mypy` hook dependencies
- Excluded Jupyter notebooks from `ruff` linting/formatting and aligned the `Makefile` lint scope (`src tests apps`) with pre-commit
- Consolidated duplicated numeric helpers: point/sample coercion into a new `fgx.mathing._shared` module, and bin-assignment into `fgx.mathing.localiting.marginalizing._shared`
- `KDEDistribution`/`WeightedKDEDistribution` accept any `DegeneratedKernel`; a normalized `Kernel` is recommended so the density integrates to 1 in more than one dimension. `FGXplanation` builds its KDE with `NormalizedGaussianKernel`

### Fixed

- Kernel bandwidth scale: `Bandwidth.from_silverman` and `Bandwidth.from_std` now square their standard-deviation inputs to match the covariance convention (`d^2 = delta^T H^{-1} delta`, normalized by `|H|^{-1/2}`), so the effective kernel bandwidth equals the requested value and kernel density estimation is scale-equivariant
- `FGXplanation.distributions("histogram")` no longer collapses to a single degenerate bin: `_histogram_locality` now builds Silverman-width bins so the histogram density is informative
- `test_smoke` now validates the exposed version format and cross-checks it against the installed package metadata instead of asserting a hard-coded value, so it no longer breaks on version bumps
- Resolved `mypy --strict` `no-any-return` errors in `LocalityContext` and `ValidationRunner` by wrapping pandas `to_numpy(...)` results in `np.asarray`
- Resolved `ruff` `B905` (`zip` without `strict=`) in the toy dataset assets and `E402` in `apps/run_validation.py`

### Removed

- Stopped tracking generated validation outputs under `apps/notebooks/results/` (now git-ignored)

[Unreleased]: https://github.com/jparisu/fgx/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/jparisu/fgx/releases/tag/v1.0.0
