# Changelog

All notable changes to `Feature Attribution Generic Explanation Framework` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `fgx.utilizing.trim_white_borders`: crop the uniform white margin from the borders of an image, removing every fully-white edge row and column until real content is reached while preserving interior whitespace and the original mode. `tolerance` also trims near-white borders (e.g. JPEG/anti-aliasing artifacts), `background` trims a non-white margin colour, and transparent borders are flattened onto the background and trimmed too. Backed by the new `fgx.utilizing.imaging` subpackage and exposed on the command line as `fgx-trim-borders` (`apps/trim_white_borders.py`). Pillow is an optional dependency declared as the `image` extra (`pip install "fgx[image]"`) and imported lazily, so `fgx` still imports without it (calling the helper without Pillow raises `ModuleNotFoundError` with an install hint).
- `class-violin` (default) and `class-box` techniques (`ClassDistributionTechnique`): for a categorical feature in a classification problem, show per category one violin/box per class of that class's predicted-probability distribution. Backed by a new `fgx.visualizing.GroupedDistributionPlot` composite (grouped box/violin, colored per series with a legend) and optional `position` / `width` on the `elementing` `BoxPlot` / `ViolinPlot`. `RenderRequest` gained `raw_feature` / `raw_probabilities`, populated by `ExplanationGridPlot` for classification models.
- Categorical study features now render inside a single `ExplanationGridPlot`: `class-dist`, `PDP-class` and `l-PDP-class` detect a categorical feature (`request.feature_kind`) and switch to discrete variants — a stacked histogram whose per-category bar height is proportional to the instance count (`categorical_counts`, default on) with bars separated by a configurable gap (`bar_width`), and a grouped violin of per-class predicted probability (both `PDP-class` and `l-PDP-class`) — while numerical columns keep the continuous curves. `StackedHistogram` gained per-sample `weights` (set `categorical_counts=False` to normalize each category to `[0, 1]` composition instead). The distribution (bottom) row draws the same count-proportional, centered, separated bars for a categorical feature (`bar_width` on `FeatureDistributionBox`).
- `fgx.visualizing.surfacing` package: backend-agnostic 3D drawing for ridgeline plots — `SurfaceFigureBuilder` (single 3D scene + axis labels/title), `RidgeArea` (filled area standing at a fixed ridge position), `Line3D`, `Scatter3D`, and the `RidgelinePlot` composite (palette-colored parallel areas with optional ground scatter and line). Reuses the existing `Color`, parameter classes, and `Canvas` wrappers; works on matplotlib and plotly.
- `fgx.explaining.surfacing` package: `FeatureDistributionSurfacePlot`, a standalone facade for the 3D single-feature prediction-distribution study (x = feature, y = prediction, z = probability). For each feature value it renders the locality-weighted Silverman-kernel KDE as a palette-colored area, with the raw `(feature, prediction)` scatter and the locality mean (dashed) on the ground plane. Supports `PDP` / `l-PDP` / `m-PDP` (default `l-PDP`) on both backends; `FeatureDistributionSurface` is the underlying renderer. A dense study grid is subsampled to `n_ridges` (default 15) evenly spaced values so the PDFs render as distinct parallel areas with comparable (un-normalized) peak heights rather than a solid surface.
- Layout and axis control for `ExplanationGridPlot` / `composing`: constrained (tight) layout, per-row shared y axes (`shared_y`), inner tick/label hiding with outer-only axis labels (`col_labels` / `row_labels` on `GridShape`), and explicit figure sizing via `width` / `height`.
- `ExpectationTechnique` ICE styling: reduced default ICE opacity, a width-weighted ICE mode (`ice_mode="width"`, used by l-PDP so ICE thickness follows the locality weight), and configurable `ice_alpha` / `ice_width`.
- Count-adaptive ICE opacity: `ice_alpha` now defaults to `None`, in which case the per-line opacity is derived from how many ICE lines effectively overlap at each x — so m-ICE (whose lines only span their own bin, far fewer overlapping than full ICE) is no longer washed out at the ICE alpha. A float `ice_alpha` still applies one flat opacity to every line. New `ice_min_alpha` (floor, default `0.15`), `ice_max_alpha` (ceiling, default `1.0`) and `ice_alpha_factor` (default `12.0`) tune the adaptive law `clip(alpha_factor / overlap, min, max)`.
- `FeatureDistributionSurface` (3D ridgeline) refinements: each per-value PDF is now scaled by its normalization factor K (`scale_by_reliability`, per dataset — the best-supported value keeps unit area and the rest shrink in proportion); a back-wall K(x) curtain is drawn as a dark-green line + area (`show_wall` / `wall_alpha` / `wall_color` / `wall_line_width`, backed by the new `fgx.visualizing.WallArea` element), with `wall_scale` to set the z value K=1 maps to (pass a shared value so several plots' walls are comparable), `wall_y` to pin the curtain to a chosen prediction plane (e.g. a shared back wall) and `show_feature_points` to mark the sampled feature values on the curtain; `area_alpha` / `scatter_alpha` are exposed; and the draw order is now scatter → mean line → wall → ridge areas (far-to-near) so the ground points no longer sit on top of the areas.
- `FeatureDistributionSurface` (3D ridgeline) exposes the per-ridge PDF outline styling via `outline_width` / `outline_alpha` (its color still follows the palette), so the ridges can be shown as prominent opaque curves over a faint fill by lowering `area_alpha` and raising the outline width. `RidgelinePlot` now lets an explicit `outline_params` override the outline width/alpha (previously the hardcoded default width always won).
- `fgx.visualizing.FilledLinePlot`: a plotter that draws a curve as a line with the area under it shaded to a baseline (composes `AreaUnderCurve` + `Line`, fill defaults to the line color at a reduced `fill_alpha`).
- Distribution-row PDF line: it now shades the area under the KDE (`pdf_fill` / `pdf_fill_alpha` on `FeatureDistributionBox`, via `FilledLinePlot`), defaults to dark green (tying the density curve to the l-PDP palette), and spans a configurable `pdf_range` — `ExplanationGridPlot` sets it to the studied-feature grid so the density curve reaches the plot edges instead of stopping where the samples end.
- Distribution-row reliability (normalization K) line now shades the area under the K line by default (`reliability_fill` / `reliability_fill_alpha` on `FeatureDistributionBox`, via `FilledLinePlot`), matching the filled PDF line.
- `ExpectationTechnique` width-mode ICE: `ice_min_width` / `ice_max_width` replace the previous fixed `0.2 + weight * ice_width`, so the per-line width range (used by l-PDP's l-ICE lines) is directly configurable.
- `ExplanationGridPlot` gained a `localities` override (`dict[str, Locality]`): custom locality objects replace the built-in `uniform`/`marginal`/`kernel` on every cell, so a fixed binning/bandwidth can be shared across columns instead of each dataset getting its own Silverman fit (e.g. one `marginal` with fixed studied-feature bins makes multi-dataset columns bin identically and comparably).
- `FeatureDistributionBox` distribution row gained `top_space_factor` (default `0.05`, so the tallest bar occupies 95% of the cell height with consistent headroom above it, on both backends) and `rug_size` (default `20.0`); the per-instance rug is drawn as larger `|` ticks. `ExplanationGridPlot` now exposes `top_space_factor` and `rug_size` (forwarded to the distribution row) plus `distribution_shared_y` (matplotlib): give every distribution cell one common y range scaled to the tallest column, so same-feature columns (e.g. `cols="dataset"`) become directly comparable instead of each auto-scaling independently. Applies to every figure's distribution row.
- `fgx.visualizing.LineCloudPlot`: a domain-agnostic plotter for many same-colored curves over a shared x with automatic, count-aware opacity (explicit `alpha`, or adaptive from the effective line overlap via `min_alpha` / `max_alpha` / `alpha_factor`), with per-curve masks and `max_lines` sub-sampling. Backed by the new `fgx.visualizing.LineBundle` element, which renders many polylines sharing one style as a single matplotlib `LineCollection` (or one `None`-separated plotly trace) — far cheaper than one artist per line for hundreds of ICE curves. Opacity-mode ICE rendering now goes through `LineCloudPlot`.
- `ComparisonTechnique` (`all`) now overlays the base-data points beneath the PDP/m-PDP/l-PDP curves.
- `ClassDensityTechnique` (`class-dist`): per-class KDE of a feature scaled by class proportion, for classification row headers.
- `StackedClassificationTechnique` exposes `scale_by_reliability` as a render param; `ExplanationGridPlot` gained `distribution_reliability` (overlay the l-PDP K line on the distribution row) and `feature_bins` (per-feature histogram bins; numerical features default to the marginal Silverman bins).
- `ExplanationSummary.reliability()` and a `k` multiplier on `band()`.
- `fgx.datasetting.classifying.PenguinsDatasetAsset` and a bundled `resources/penguins_dataset.csv`.

### Fixed
- `ViolinPlot` (matplotlib) now colors the extrema line-collections (`cbars` / `cmins` / `cmaxes` and any mean/median lines) to match the violin's own color; previously they defaulted to the next entry in the property cycle, so the min-max bar in each violin came out a different (and inconsistent) color.
- Classification techniques now share one class→color mapping (the model's class order, threaded through `RenderRequest.classes`), so a class keeps the same color across the scatter, stacked, and density rows instead of `RawDataTechnique` / `ClassDensityTechnique` coloring by first appearance.
- `MarginalPDPTechnique` draws its mean line broken at bin edges (`segmented_mean`, via NaN gaps detected where the active-instance set changes) so m-PDP renders as disconnected per-bin segments instead of a continuous curve.
- `ComparisonTechnique` (`all`) draws its l-PDP curve width-weighted by reliability.
- `ExplanationGridPlot.categorical_features` treats numerically-encoded features as categorical (one histogram bar per category, no rug, no reliability line).
- `BinLimits.from_silverman_bins`: equal-width bins whose *count* comes from the Silverman width but whose breakpoints span exactly `[min, max]`, so the marginal locality bins (and the reused distribution histograms) are centered and cover the data range instead of overshooting it. Wired into the built-in marginal locality and `ExplanationGridPlot`'s histogram bins.
- Expectation techniques gained `show_points` (overlay the base-data scatter, with `point_color` / `point_alpha` / `point_size`); `ComparisonTechnique` (`all`) now draws its l-PDP curve width-weighted by reliability; `ClassDensityTechnique` normalizes densities to the global peak, hides the (meaningless) y ticks, and adds a class-color legend.
- Built-in `marginal` locality now combines dimensions by product instead of averaging. Because complement features are held at the reference instance's own value in the virtual grid (always the same bin), averaging diluted the weight to `0.5` on a studied-bin mismatch, collapsing m-PDP toward PDP. The weight is now pure studied-feature bin membership (`0`/`1`), so m-PDP and m-ICE are correctly local and staggered.

### Added
- `PDP-class` / `l-PDP-class` gained an optional boundary-std overlay (`show_boundary_std`, off by default; `std_k`, `std_linewidth`): at each boundary between two stacked class areas it draws a pair of dashed lines at the cumulative-probability boundary ± (locality-weighted) std, each in the neighboring area's color so it contrasts with its fill. Shows the spread of the per-class probability directly on the stacked area.

### Changed
- `PDP-class` now uses a grouped **violin** (was a box) for categorical study features, matching `l-PDP-class`.
- Categorical `PDP-class` / `l-PDP-class` are now locality-aware (previously both grouped the *observed* predicted probabilities by category and rendered identically): `PDP-class` (uniform) shows the **interventional** per-class distribution — every instance forced to each category, from the per-instance ICE curves — while `l-PDP-class` uses a categorical **indicator** locality (weight 1 for the same category, 0 otherwise; the Gaussian kernel is not applied to category codes), i.e. only the instances that actually belong to each category. The two rows now differ.
- `tests/manual/lpdp_paper_experiments.ipynb` `style_toy` now labels every row with a panel letter including the bottom distribution row (previously skipped), and takes an optional `titles` list to caption each column; the non-uniform comparison figures caption their columns with the dataset names (`SHOW_COL_TITLES` / `TOY_COL_TITLES`). The `classification_nonuniform` and `penguins` figures overlay the class-boundary ± std band (`SHOW_CLASS_STD`).
- `tests/manual/lpdp_paper_experiments.ipynb` gained a `classification_nonuniform` figure (the classification layout over the three non-uniform datasets, with the reliability line filled) and a `bikes_temp_3d` figure (the `temp` 3D prediction-distribution surface from two view angles); the penguins figure now shows the `island` category names on the axis (integer-encoded only for the model/coring), disables per-row y-sharing (`shared_y=False`) so the count-scaled `island` bars do not dwarf the density cells, and its `class-dist`/distribution rows use the count-proportional, separated categorical bars.
- `tests/manual/lpdp_paper_experiments.ipynb` reworked to match the paper: bounded-normal (resampled, not clipped) synthetic datasets, a fine study-feature grid, sigmoid classification probabilities, a `WEIGHTED_STACKED` toggle, and marginal-bin histograms (12 bins for `mnth`). The `uniform_pdp` figure now sets `ice_alpha` per technique, and a closing "Dataset statistics & locality parameters" section reports, per dataset, the per-attribute (and per-class) mean/std plus the l-PDP kernel bandwidth and m-PDP marginal bin width/count actually used. The 3D section now renders one `FeatureDistributionSurfacePlot` per toy dataset with shared view (`ELEV_3D` / `AZIM_3D`), ridge count (`N_RIDGES_3D`) and shared x/y limits; the probability (z) axis is per-dataset by default (`SHARE_Z_3D`) so wide-prediction datasets are not dwarfed, with parameters for the PDF/points/wall styling (`LPDP_ALPHA`, `POINTS_ALPHA`, `WALL_AREA_ALPHA`, `WALL_LINE_WIDTH`, `WALL_POINTS_SIZE`, `PDF_WEIGHT_PROPORTION`, `SHOW_FEATURE_POINTS`, `USE_TICKS_IN_LABELS`). A `style_toy` helper gives the toy-dataset grid figures a paper look (panel letters a)/b)/c) instead of technique y-labels, no x/y tick marks, and tight `±π·1.05` x-limits); penguins/bikes are left unchanged.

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
