# Makefile Developer Guide

This document describes the local automation exposed by [`Makefile`](../Makefile).
Use these commands to run the same kinds of checks that are wired into pre-commit and GitHub Actions.

## General Usage

Run a target with:

```bash
make <target>
```

Override supported variables with standard Make syntax:

```bash
make test TEST_ARGS="-q"
make precommit PRE_COMMIT_ARGS="--files pyproject.toml"
make docs DOCS_ARGS="--strict --verbose"
```

The Makefile resolves commands through `.venv` when it exists and falls back to `python3` otherwise.

## Variables

### `VENV`

Path of the local virtual environment created by `make install`.

Default:

```bash
VENV=.venv
```

Example:

```bash
make install VENV=.venv312
```

### `PYTHON`

Fallback Python executable used when `.venv` does not exist.

Default:

```bash
PYTHON=python3
```

Example:

```bash
make install-current PYTHON=python3.12
```

### `PRE_COMMIT_ARGS`

Arguments forwarded to `pre-commit run`.

Default:

```bash
PRE_COMMIT_ARGS=--all-files
```

Examples:

```bash
make precommit PRE_COMMIT_ARGS="--files Makefile pyproject.toml"
make precommit PRE_COMMIT_ARGS="ruff --all-files"
```

### `PRE_COMMIT_SKIP`

Comma-separated list of hook ids skipped during `make precommit`.

Default:

```bash
PRE_COMMIT_SKIP=
```

Example:

```bash
make precommit PRE_COMMIT_SKIP=mkdocs
```

### `PYLINTHOME`

Writable directory used by pylint to store its local cache.
This keeps pylint working in sandboxed or read-only home-directory setups.

Default:

```bash
PYLINTHOME=.pylint.d
```

### `TEST_ARGS`

Extra pytest arguments used by `make test`.

Default:

```bash
TEST_ARGS=-v
```

Examples:

```bash
make test TEST_ARGS="-q"
make test TEST_ARGS="-k import -q"
```

### `COV_ARGS`

Coverage arguments appended by `make test-cov`.

Default:

```bash
COV_ARGS=--cov=fgx --cov-report=xml --cov-report=term
```

Example:

```bash
make test-cov COV_ARGS="--cov=fgx --cov-report=html --cov-report=term-missing"
```

### `DOCS_ARGS`

Arguments forwarded to `mkdocs build` in `make docs`.

Default:

```bash
DOCS_ARGS=--strict
```

Example:

```bash
make docs DOCS_ARGS="--strict --verbose"
```

## Targets

### `make help`

Print a short summary of the available targets.

### `make venv`

Create the virtual environment configured by `VENV`.

### `make install`

Create `VENV` if needed and install `.[dev]` into it.
This is the recommended first step for local development.

### `make install-current`

Install `.[dev]` into the current Python environment instead of `.venv`.
This is what GitHub Actions uses.

### `make ensure-git`

Create a local `.git` directory if one is missing.
This is mainly a helper target for `make precommit`.

### `make precommit`

Run the configured pre-commit hooks.
By default it runs against all files.

Examples:

```bash
make precommit
make precommit PRE_COMMIT_ARGS="--files Makefile"
make precommit PRE_COMMIT_SKIP=mkdocs
```

### `make ruff`

Run `ruff check` on `src/` and `tests/`.

### `make format-check`

Run `ruff format --check` on `src/` and `tests/` without changing files.

### `make typecheck`

Run `mypy --config-file=pyproject.toml src/fgx`.

### `make spell`

Run `codespell` across the repository using `.spelling/.codespellrc`.
When the standalone `codespell` module is not installed in the active Python
environment, this target falls back to the configured pre-commit `codespell`
hook.

### `make pylint-complexity`

Run the focused pylint policy check for line length, file size, statement count, and complexity.

### `make pylint`

Run the default pylint analysis on `src/fgx`.

### `make lint`

Run the full local static quality suite in this order:

1. `make ruff`
2. `make format-check`
3. `make typecheck`
4. `make spell`
5. `make pylint-complexity`
6. `make pylint`

This target is the closest local equivalent to the GitHub quality workflow plus the pre-commit Python checks.

### `make format`

Run Ruff auto-fixes and then apply Ruff formatting to `src/` and `tests/`.

### `make test`

Run `pytest tests` plus `TEST_ARGS`.

Examples:

```bash
make test
make test TEST_ARGS="-k import -q"
```

### `make test-cov`

Run the test suite with coverage enabled using `COV_ARGS`.

### `make docs`

Build the MkDocs site using `DOCS_ARGS`.

### `make docs-serve`

Serve the MkDocs site locally, usually at `http://127.0.0.1:8000/`.

### `make build`

Remove `build/` and `dist/`, then create fresh source and wheel distributions.

### `make build-check`

Run `make build` and then validate the generated distributions with Twine.

### `make check`

Run the main repository validation suite:

1. `make lint`
2. `make test`
3. `make docs`
4. `make build-check`

Use this target before opening a pull request when you want one high-signal command.

### `make clean`

Remove common generated artifacts and caches:

- `build/`
- `dist/`
- `.coverage`
- `.pytest_cache/`
- `.mypy_cache/`
- `.ruff_cache/`
- `site/`
- `coverage.xml`
