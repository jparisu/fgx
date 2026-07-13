# Changelog

All notable changes to `Feature Attribution Generic Explanation Framework` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `class-violin` (default) and `class-box` techniques (`ClassDistributionTechnique`): for a categorical feature in a classification problem, show per category one violin/box per class of that class's predicted-probability distribution. Backed by a new `fgx.visualizing.GroupedDistributionPlot` composite (grouped box/violin, colored per series with a legend) and optional `position` / `width` on the `elementing` `BoxPlot` / `ViolinPlot`. `RenderRequest` gained `raw_feature` / `raw_probabilities`, populated by `ExplanationGridPlot` for classification models.
- Categorical study features now render inside a single `ExplanationGridPlot`: `class-dist`, `PDP-class` and `l-PDP-class` detect a categorical feature (`request.feature_kind`) and switch to discrete variants — a stacked histogram of the class composition, a box, and a violin of per-class predicted probability — while numerical columns keep the continuous curves. `StackedHistogram` gained per-sample `weights` (used to normalize the class composition to `[0, 1]`).
- `fgx.visualizing.surfacing` package: backend-agnostic 3D drawing for ridgeline plots — `SurfaceFigureBuilder` (single 3D scene + axis labels/title), `RidgeArea` (filled area standing at a fixed ridge position), `Line3D`, `Scatter3D`, and the `RidgelinePlot` composite (palette-colored parallel areas with optional ground scatter and line). Reuses the existing `Color`, parameter classes, and `Canvas` wrappers; works on matplotlib and plotly.
- `fgx.explaining.surfacing` package: `FeatureDistributionSurfacePlot`, a standalone facade for the 3D single-feature prediction-distribution study (x = feature, y = prediction, z = probability). For each feature value it renders the locality-weighted Silverman-kernel KDE as a palette-colored area, with the raw `(feature, prediction)` scatter and the locality mean (dashed) on the ground plane. Supports `PDP` / `l-PDP` / `m-PDP` (default `l-PDP`) on both backends; `FeatureDistributionSurface` is the underlying renderer. A dense study grid is subsampled to `n_ridges` (default 15) evenly spaced values so the PDFs render as distinct parallel areas with comparable (un-normalized) peak heights rather than a solid surface.
- Layout and axis control for `ExplanationGridPlot` / `composing`: constrained (tight) layout, per-row shared y axes (`shared_y`), inner tick/label hiding with outer-only axis labels (`col_labels` / `row_labels` on `GridShape`), and explicit figure sizing via `width` / `height`.
- `ExpectationTechnique` ICE styling: reduced default ICE opacity, a width-weighted ICE mode (`ice_mode="width"`, used by l-PDP so ICE thickness follows the locality weight), and configurable `ice_alpha` / `ice_width`.
- `ComparisonTechnique` (`all`) now overlays the base-data points beneath the PDP/m-PDP/l-PDP curves.
- `ClassDensityTechnique` (`class-dist`): per-class KDE of a feature scaled by class proportion, for classification row headers.
- `StackedClassificationTechnique` exposes `scale_by_reliability` as a render param; `ExplanationGridPlot` gained `distribution_reliability` (overlay the l-PDP K line on the distribution row) and `feature_bins` (per-feature histogram bins; numerical features default to the marginal Silverman bins).
- `ExplanationSummary.reliability()` and a `k` multiplier on `band()`.
- `fgx.datasetting.classifying.PenguinsDatasetAsset` and a bundled `resources/penguins_dataset.csv`.

### Fixed
- Classification techniques now share one class→color mapping (the model's class order, threaded through `RenderRequest.classes`), so a class keeps the same color across the scatter, stacked, and density rows instead of `RawDataTechnique` / `ClassDensityTechnique` coloring by first appearance.
- `MarginalPDPTechnique` draws its mean line broken at bin edges (`segmented_mean`, via NaN gaps detected where the active-instance set changes) so m-PDP renders as disconnected per-bin segments instead of a continuous curve.
- `ComparisonTechnique` (`all`) draws its l-PDP curve width-weighted by reliability.
- `ExplanationGridPlot.categorical_features` treats numerically-encoded features as categorical (one histogram bar per category, no rug, no reliability line).
- `BinLimits.from_silverman_bins`: equal-width bins whose *count* comes from the Silverman width but whose breakpoints span exactly `[min, max]`, so the marginal locality bins (and the reused distribution histograms) are centered and cover the data range instead of overshooting it. Wired into the built-in marginal locality and `ExplanationGridPlot`'s histogram bins.
- Expectation techniques gained `show_points` (overlay the base-data scatter, with `point_color` / `point_alpha` / `point_size`); `ComparisonTechnique` (`all`) now draws its l-PDP curve width-weighted by reliability; `ClassDensityTechnique` normalizes densities to the global peak, hides the (meaningless) y ticks, and adds a class-color legend.
- Built-in `marginal` locality now combines dimensions by product instead of averaging. Because complement features are held at the reference instance's own value in the virtual grid (always the same bin), averaging diluted the weight to `0.5` on a studied-bin mismatch, collapsing m-PDP toward PDP. The weight is now pure studied-feature bin membership (`0`/`1`), so m-PDP and m-ICE are correctly local and staggered.

### Changed
- `tests/manual/lpdp_paper_experiments.ipynb` reworked to match the paper: bounded-normal (resampled, not clipped) synthetic datasets, a fine study-feature grid, sigmoid classification probabilities, a `WEIGHTED_STACKED` toggle, and marginal-bin histograms (12 bins for `mnth`).

### Added (earlier in this release)
- Paper-faithful explanation techniques in `fgx.explaining.techniquing`: PDP, m-PDP and l-PDP now render ICE lines plus the mean curve with the paper palette (blue / brown / green), ICE lines are clipped by locality weight (full for PDP, per-bin for m-PDP, local for l-PDP), and the l-PDP mean width follows the reliability. Added `l-PDP-std` (two-level weighted-std band), `all` (`ComparisonTechnique`, overlaying PDP/m-PDP/l-PDP), and stacked per-class `PDP-class` / `l-PDP-class` (`StackedClassificationTechnique`).
- `ExplanationSummary.reliability()` (normalized locality mass `K_{x_S}`) and a `k` multiplier on `ExplanationSummary.band()` for multi-sigma bands.
- `ExplanationGridPlot` gained a `distribution_pdf` option that overlays a KDE density curve on the distribution row, and raw-data scatter now colors points by predicted class for classification.
- `fgx.datasetting.classifying.PenguinsDatasetAsset`: the Palmer Penguins classification dataset (bundled CSV under `resources/`).
- `tests/manual/lpdp_paper_experiments.ipynb`: a notebook reproducing every 2-D grid figure from the l-PDP paper (uniform_pdp, non_uniform_pdp, lpdp, all, classification, penguins, bikes_all).
- `fgx.coring.summarizing` package: `ExplanationSummary` turns an `FGXplanation` into locality-weighted plottable series (`Curve` PDP curve, `ICEBundle` per-instance curves with normalized weights, `Band` uncertainty envelope), with numerical/categorical feature-kind awareness and class selection. Backend-agnostic.
- `fgx.visualizing.plotting` package: derived, domain-agnostic plotters that convert generic math objects into composite plots by reusing `elementing` — `LinePlot`, `MultiLinePlot`, `WeightedLinePlot`, `BandPlot`, `DistributionPlot`, `RugPlot`, `ScatterPlot` (with `from_hyperplane` / `from_distribution` bridges to `fgx.mathing`).
- `fgx.visualizing.composing` package: a backend-agnostic figure/grid abstraction (`GridShape`, `FigureBuilder`, `MatplotlibFigureBuilder`, `PlotlyFigureBuilder`, `PanelGrid`) that yields per-cell `Canvas` objects for a rows×columns grid plus an optional shorter distribution row. The plotly builder stages per-cell figures and merges their traces into a `make_subplots` master, leaving `elementing` untouched.
- `fgx.explaining` top-level module: `ExplanationGridPlot` plots explanation techniques on a customizable grid. Rows/columns bind to any of technique, feature, or dataset (generic dimension binding); an optional per-column `FeatureDistributionBox` shows the study-feature distribution. Ships an extensible `TechniqueRegistry` with built-in `PDP` (uniform), `l-PDP` (kernel), `m-PDP` (marginal), and `raw` techniques, and accepts either an `ExplanationContext` or pre-generated `FGXplanation`s. Works on both backends.
- `docs/explaining.md` user guide for the explanation grid plots.
- `fgx.visualizing.elementing` package: a backend-agnostic data-plotting element layer that renders identical figures through either matplotlib or plotly.
  - `canvasing`: `Canvas`, `MatplotlibCanvas`, and `PlotlyCanvas` thin wrappers around an existing axes/figure, exposing `save` and `show`.
  - `basing`: abstract `DataPlotter` and `DataPlotterParameter` with alias resolution, type validation, default merging (`merge_defaults`), and `to_matplotlib`/`to_plotly` kwarg conversion.
  - `pointing`: `Point`, `Scatter`, `ErrorBar` (and their parameter classes).
  - `lining`: `Line`, `WeightedWidthLine`, `WeightedOpacityLine` (and their parameter classes).
  - `spanning`: `Area`, `AreaUnderCurve`, `AreaBetweenCurve`, `StackedArea` (and their parameter classes).
  - `histograming`: `Histogram`, `StackedHistogram` (and their parameter classes).
  - `boxing`: `BoxPlot`, `ViolinPlot` (and their parameter classes).
  - `grouping`: `Empty` placeholder and `Collection` container elements.
- `docs/visualizing.md` user guide for the visualizing elements.

### Changed
- Added `kaleido` as a runtime dependency so `PlotlyCanvas.save` can export static images via `plotly.Figure.write_image`.
- Added a `plotly.*` `mypy` override (`ignore_missing_imports`) since plotly ships no type information.

## [0.5.0] - 2026-07-02

### Fixed
- Kernel bandwidth scale: `Bandwidth.from_silverman` and `Bandwidth.from_std` now square their standard-deviation inputs to match the covariance convention (`d^2 = delta^T H^{-1} delta`, normalized by `|H|^{-1/2}`), so the effective kernel bandwidth equals the requested value and kernel density estimation is scale-equivariant
- `FGXplanation.distributions("histogram")` no longer collapses to a single degenerate bin: `_histogram_locality` now builds Silverman-width bins so the histogram density is informative
- `test_smoke` now validates the exposed version format and cross-checks it against the installed package metadata instead of asserting a hard-coded value, so it no longer breaks on version bumps
- Resolved `mypy --strict` `no-any-return` errors in `LocalityContext` and `ValidationRunner` by wrapping pandas `to_numpy(...)` results in `np.asarray`
- Resolved `ruff` `B905` (`zip` without `strict=`) in the toy dataset assets and `E402` in `apps/run_validation.py`

### Changed
- Bumped version to `0.5.0`
- Added type-stub dependencies (`pandas-stubs`, `scipy-stubs`, `types-tqdm`, `types-PyYAML`) to the `dev` and `lint` extras so local `mypy` matches the pre-commit configuration
- Added `tqdm` and `types-tqdm` to the pre-commit `mypy` hook dependencies
- Excluded Jupyter notebooks from `ruff` linting/formatting and aligned the `Makefile` lint scope (`src tests apps`) with pre-commit
- Consolidated duplicated numeric helpers: point/sample coercion into a new `fgx.mathing._shared` module, and bin-assignment into `fgx.mathing.localiting.marginalizing._shared`

### Removed
- Stopped tracking generated validation outputs under `apps/notebooks/results/` (now git-ignored)

### Added
- `fgx.mathing.localiting.kerneling.DegeneratedKernel`: the (renamed) base kernel class for local-PDP weighting, which is not required to integrate to 1; the concrete `GaussianKernel`, `EpanechnikovKernel`, `UniformKernel`, and `TriangularKernel` now derive from it
- `fgx.mathing.localiting.kerneling.Kernel`: an abstract subclass of `DegeneratedKernel` that normalizes the kernel to integrate to 1 (a proper density), plus the concrete `NormalizedGaussianKernel` for kernel density estimation
- `KDEDistribution.sample` now samples from the smoothed Gaussian kernel density (weighted-bootstrap center plus bandwidth-covariance noise) instead of only bootstrapping stored rows; non-Gaussian kernels keep the documented bootstrap fallback

### Changed
- `KDEDistribution`/`WeightedKDEDistribution` accept any `DegeneratedKernel`; a normalized `Kernel` is recommended so the density integrates to 1 in more than one dimension. `FGXplanation` builds its KDE with `NormalizedGaussianKernel`

### Added (initial 0.4.0 scope)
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
- bike-sharing and validation-suite example resources under `resources/`, plus the datasetting walkthrough in `docs/getting-started.md`

[Unreleased]: https://github.com/jparisu/fgx/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/jparisu/fgx/compare/v0.1.0...v0.5.0
