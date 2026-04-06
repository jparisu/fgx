# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project structure
    - Documentation
    - CI/CD workflows with GitHub Actions
    - Pre-commit hooks for code quality
- Added `fgx.mathing.randoming.RandomGenerator` as the first library class with
  deterministic seeding, explicit pure-random seeding, convenience aliases, and
  sequence selection helpers
- Added `fgx.mathing.locating` with kernel-based locality utilities
  (`Bandwidth`, `Kernel`, `GaussianKernel`, `EpanechnikovKernel`) and
  margin-based locality utilities (`MarginalLocality`, `Marginal`)
- Added the shared `fgx.mathing.locating.Locality` abstraction and Silverman
  rule-of-thumb default bandwidth support on `Bandwidth`
- Added `fgx.mathing.distributing` with a shared `Distribution` API,
  parametric continuous distributions (`NormalDistribution`,
  `UniformDistribution`, `ExponentialDistribution`), and sampling-based
  histogram/KDE distributions including weighted variants

### Changed
- Aligned repository guidance so `docs/` is public documentation and `devs/` is internal design material
- Cleaned stale project references from pre-commit configuration
- Standardized Python version references to `>=3.12`
- Aligned GitHub Actions with local Makefile targets and the pre-commit quality suite
- Documented the Makefile inline and added internal developer guidance for its targets and arguments
- Standardized long-task guidance around feature-specific `tasks/<feature-slug>.md` ledgers and removed the prior fixed-name task-ledger convention

[Unreleased]: https://github.com/jparisu/fgx/compare/jparisu/v0.2.0...HEAD
