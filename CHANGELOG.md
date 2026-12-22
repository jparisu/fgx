# Changelog

All notable changes to fgx are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- Web app: Python no longer fails to start with "Micropip internal error:
  attempted to install wheel before downloading it?". The worker now unpacks
  the fgx wheel with `pyodide.unpackArchive` instead of micropip.

## [1.0.0] - 2026-12-22

First public release.

[1.0.0]: https://github.com/jparisu/fgx/releases/tag/v1.0.0
