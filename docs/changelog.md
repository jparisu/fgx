# Changelog

All notable changes to `Feature Attribution Generic Explanation Framework` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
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

[Unreleased]: https://github.com/jparisu/fgx/compare/v0.1.0...HEAD
