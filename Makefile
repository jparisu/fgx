# Declare the public targets so make never confuses them with file names.
.PHONY: help venv install install-current ensure-git precommit ruff format-check typecheck spell pylint-complexity pylint lint format test test-cov docs docs-serve build build-check check clean

# Path of the local virtual environment used by install.
VENV ?= .venv
# Python executable used when no virtual environment is active.
PYTHON ?= python3
# Arguments forwarded to pre-commit after `make precommit`.
PRE_COMMIT_ARGS ?= --all-files
# Hook ids skipped when running pre-commit.
PRE_COMMIT_SKIP ?=
# Writable pylint cache directory used in sandboxed environments.
PYLINTHOME ?= .pylint.d
# Extra arguments forwarded to pytest in `make test`.
TEST_ARGS ?= -v
# Coverage arguments forwarded to pytest in `make test-cov`.
COV_ARGS ?= --cov=fgx --cov-report=xml --cov-report=term
# Extra arguments forwarded to `mkdocs build`.
DOCS_ARGS ?= --strict
# Source directories checked by Ruff.
SRC_DIRS := src tests
# Package directory checked by mypy and pylint.
PACKAGE_DIR := src/fgx
# Test directory passed to pytest.
TEST_DIR := tests

# Python executable resolved from the virtual environment when available.
RUN_PYTHON = $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,$(PYTHON))
# Pip command bound to the active Python executable.
RUN_PIP = $(RUN_PYTHON) -m pip
# Pre-commit command bound to the active Python executable.
RUN_PRE_COMMIT = $(RUN_PYTHON) -m pre_commit
# Ruff command bound to the active Python executable.
RUN_RUFF = $(RUN_PYTHON) -m ruff
# Mypy command bound to the active Python executable.
RUN_MYPY = $(RUN_PYTHON) -m mypy
# Pytest command bound to the active Python executable.
RUN_PYTEST = $(RUN_PYTHON) -m pytest
# MkDocs command bound to the active Python executable.
RUN_MKDOCS = $(RUN_PYTHON) -m mkdocs
# Build command bound to the active Python executable.
RUN_BUILD = $(RUN_PYTHON) -m build
# Twine command bound to the active Python executable.
RUN_TWINE = $(RUN_PYTHON) -m twine
# Codespell command bound to the active Python executable.
RUN_CODESPELL = $(RUN_PYTHON) -m codespell
# Pylint command bound to the active Python executable.
RUN_PYLINT = PYLINTHOME=$(PYLINTHOME) $(RUN_PYTHON) -m pylint

# Print a short summary of the supported Make targets.
help:
	@printf '%s\n' \
		'Available targets:' \
		'  make install        Create $(VENV) and install dev dependencies' \
		'  make install-current Install dev dependencies into the current Python environment' \
		'  make precommit      Run the configured pre-commit hooks on all files' \
		'  make lint           Run ruff, format check, mypy, codespell, and pylint checks' \
		'  make format         Auto-fix formatting and lint issues supported by ruff' \
		'  make test           Run the pytest suite' \
		'  make test-cov       Run pytest with coverage reporting' \
		'  make docs           Build the MkDocs site strictly' \
		'  make docs-serve     Serve the MkDocs site locally' \
		'  make build-check    Build the distribution and run twine checks' \
		'  make check          Run the full local quality suite'

# Create the local virtual environment directory.
venv:
	$(PYTHON) -m venv $(VENV)

# Install the development dependencies into the local virtual environment.
install: venv
	$(RUN_PIP) install --upgrade pip
	$(RUN_PIP) install -e ".[dev]"

# Install the development dependencies into the current Python environment.
install-current:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

# Ensure pre-commit can run even if the repository metadata is missing locally.
ensure-git:
	@if [ ! -d .git ]; then git init -q; fi

# Run the configured pre-commit hooks with optional skip and argument overrides.
precommit: ensure-git
	SKIP=$(PRE_COMMIT_SKIP) $(RUN_PRE_COMMIT) run $(PRE_COMMIT_ARGS)

# Run Ruff lint checks on source and test files.
ruff:
	$(RUN_RUFF) check $(SRC_DIRS)

# Check Python formatting without modifying files.
format-check:
	$(RUN_RUFF) format --check $(SRC_DIRS)

# Run mypy type checking on the package.
typecheck:
	$(RUN_MYPY) --config-file=pyproject.toml $(PACKAGE_DIR)

# Run codespell across the repository using the configured spelling file.
spell:
	@if $(RUN_PYTHON) -m codespell --version >/dev/null 2>&1; then \
		$(RUN_CODESPELL) --config .spelling/.codespellrc .; \
	else \
		$(RUN_PRE_COMMIT) run codespell --all-files; \
	fi

# Run the strict pylint size and complexity policy checks.
pylint-complexity:
	$(RUN_PYLINT) --recursive=y --disable=all --enable=line-too-long,too-many-lines,too-many-statements,too-many-branches --max-line-length=120 --score=n $(PACKAGE_DIR)

# Run the default pylint analysis on the package.
pylint:
	$(RUN_PYLINT) --module-naming-style=any --max-line-length=120 $(PACKAGE_DIR)

# Run the full static quality suite used for local validation.
lint: ruff format-check typecheck spell pylint-complexity pylint

# Auto-fix lint and formatting issues supported by Ruff.
format:
	$(RUN_RUFF) check --fix $(SRC_DIRS)
	$(RUN_RUFF) format $(SRC_DIRS)

# Run the pytest suite with optional extra test arguments.
test:
	$(RUN_PYTEST) $(TEST_DIR) $(TEST_ARGS)

# Run the pytest suite with coverage reporting enabled.
test-cov:
	$(RUN_PYTEST) $(TEST_DIR) -v $(COV_ARGS)

# Build the MkDocs documentation site with the configured options.
docs:
	$(RUN_MKDOCS) build $(DOCS_ARGS)

# Serve the MkDocs documentation site locally for interactive preview.
docs-serve:
	$(RUN_MKDOCS) serve

# Build the source and wheel distributions from a clean dist directory.
build:
	rm -rf build dist
	$(RUN_BUILD)

# Validate the built distributions with twine after packaging.
build-check: build
	$(RUN_TWINE) check dist/*

# Run the full repository validation suite used outside coverage jobs.
check: lint test docs build-check

# Remove local build artifacts and common tool caches.
clean:
	rm -rf build dist .coverage .pytest_cache .mypy_cache .ruff_cache .pylint.d site coverage.xml
