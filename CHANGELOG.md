# Changelog

All notable changes to fgx are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- Plots no longer fail with `ValueError: Invalid RGBA argument` on matplotlib 3.10
  (seen in the README example on Google Colab). Colors now reach matplotlib and plotly
  as `'#RRGGBBAA'` hex strings everywhere, so `DataPlotterParameter.to_matplotlib()` and
  `to_plotly()` return hex strings instead of RGBA tuples and `'rgba(...)'` strings.

## [1.0.0] - 2026-12-22

First public release.

[Unreleased]: https://github.com/jparisu/fgx/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/jparisu/fgx/releases/tag/v1.0.0
