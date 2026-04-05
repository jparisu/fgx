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

### Changed
- Aligned repository guidance so `docs/` is public documentation and `devs/` is internal design material
- Cleaned stale project references from pre-commit configuration
- Standardized Python version references to `>=3.12`
- Aligned GitHub Actions with local Makefile targets and the pre-commit quality suite
- Documented the Makefile inline and added internal developer guidance for its targets and arguments

[Unreleased]: https://github.com/jparisu/fgx/compare/jparisu/v0.2.0...HEAD
