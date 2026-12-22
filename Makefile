# Developer commands. Every Python tool runs from the virtual environment in
# $(VENV); create it and install fgx with `make install`. Run `make` for help.

.DEFAULT_GOAL := help
.PHONY: help venv install test coverage lint format precommit docs serve-docs docs-check \
	docs-figures build web-wheel experiments examples devdocs-data diagrams devdocs web web-test clean

VENV ?= .venv
PYTHON ?= python3
TEST_ARGS ?= tests
# Extra `python -m build` options, e.g. BUILD_ARGS=--no-isolation to build offline.
BUILD_ARGS ?=
WEB_PORT ?= 8000
LINT_PATHS := src tests apps docs/scripts web examples devs/documentation/tools
# PlantUML renders the diagrams of the developer pages (needs Java and Graphviz).
PLANTUML_VERSION ?= 1.2024.7
PLANTUML_JAR ?= .cache/plantuml/plantuml-$(PLANTUML_VERSION).jar
PLANTUML_URL := https://repo1.maven.org/maven2/net/sourceforge/plantuml/plantuml/$(PLANTUML_VERSION)/plantuml-$(PLANTUML_VERSION).jar

VENV_BIN := $(VENV)/bin
VENV_PYTHON := $(VENV_BIN)/python

# Writes apps/experiments/wheels/manifest.json, which tells the web app which wheel to load
# (the same file .github/workflows/pages.yml writes).
define WEB_MANIFEST_SCRIPT
import json
import pathlib

wheels = sorted(pathlib.Path("apps/experiments/wheels").glob("fgx-*.whl"))
if len(wheels) != 1:
    raise SystemExit(f"Expected exactly one fgx wheel in apps/experiments/wheels, found {len(wheels)}.")
manifest = pathlib.Path("apps/experiments/wheels/manifest.json")
manifest.write_text(json.dumps({"wheel": wheels[0].name}) + "\n")
print(manifest.read_text(), end="")
endef
export WEB_MANIFEST_SCRIPT

help: ## Show this help.
	@echo "Usage: make <target>"
	@awk 'BEGIN {FS = ":.*## "} /^[a-z][a-z-]*:.*## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

$(VENV_PYTHON):
	$(PYTHON) -m venv $(VENV)

venv: $(VENV_PYTHON) ## Create the virtual environment in .venv.

install: $(VENV_PYTHON) ## Install fgx in editable mode with every development extra.
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install -e ".[dev]"

test: ## Run the test suite (TEST_ARGS selects the tests, default: tests).
	MPLBACKEND=Agg $(VENV_PYTHON) -m pytest $(TEST_ARGS)

coverage: ## Run the tests with the coverage report; fails under the pyproject.toml threshold.
	MPLBACKEND=Agg $(VENV_PYTHON) -m pytest --cov --cov-report=term-missing --cov-report=xml $(TEST_ARGS)

lint: ## Ruff, format check, mypy and codespell with the versions installed in .venv.
	$(VENV_BIN)/ruff check $(LINT_PATHS)
	$(VENV_BIN)/ruff format --check $(LINT_PATHS)
	$(VENV_BIN)/mypy src/fgx
	$(VENV_BIN)/codespell --config .spelling/.codespellrc

format: ## Apply ruff fixes and formatting.
	$(VENV_BIN)/ruff check --fix $(LINT_PATHS)
	$(VENV_BIN)/ruff format $(LINT_PATHS)

precommit: ## Run every pre-commit hook on all files (the pinned versions that CI uses).
	$(VENV_BIN)/pre-commit run --all-files

docs: ## Build the documentation strictly (warnings fail) into site/.
	$(VENV_BIN)/mkdocs build --strict

serve-docs: ## Preview the documentation at http://127.0.0.1:8000.
	$(VENV_BIN)/mkdocs serve

docs-check: ## Run every code example of the documentation.
	MPLBACKEND=Agg $(VENV_PYTHON) docs/scripts/check_snippets.py

docs-figures: ## Regenerate the figures of the documentation in docs/images.
	MPLBACKEND=Agg $(VENV_PYTHON) docs/scripts/generate_figures.py

build: ## Build the sdist and the wheel into dist/.
	$(VENV_PYTHON) -m build $(BUILD_ARGS)

web-wheel: ## Build a fresh fgx wheel and its manifest into apps/experiments/wheels.
	rm -f apps/experiments/wheels/fgx-*.whl apps/experiments/wheels/manifest.json
	$(VENV_PYTHON) -m build --wheel --outdir apps/experiments/wheels $(BUILD_ARGS)
	$(VENV_PYTHON) -c "$$WEB_MANIFEST_SCRIPT"

experiments: web-wheel ## Serve the web app alone at http://127.0.0.1:8000.
	$(VENV_PYTHON) -m http.server --bind 127.0.0.1 --directory apps/experiments $(WEB_PORT)

examples: ## Run every example and compute the figure data of the developer pages (fails if one breaks).
	MPLBACKEND=Agg $(VENV_PYTHON) examples/build.py

devdocs-data: examples ## Generate the data of the developer pages from the source and the examples.
	$(VENV_PYTHON) devs/documentation/tools/build_imports.py

$(PLANTUML_JAR):
	mkdir -p $(dir $(PLANTUML_JAR))
	curl -fsSL -o $@ $(PLANTUML_URL)

diagrams: $(PLANTUML_JAR) ## Render the diagrams of the developer pages to SVG (downloads PlantUML once; needs Java and Graphviz).
	PLANTUML_JAR=$(PLANTUML_JAR) $(VENV_PYTHON) devs/documentation/tools/render_diagrams.py

devdocs: devdocs-data ## Serve the developer pages alone at http://127.0.0.1:8000 (make diagrams draws their diagrams).
	$(VENV_PYTHON) -m http.server --bind 127.0.0.1 --directory devs/documentation $(WEB_PORT)

web: web-wheel devdocs-data ## Build the whole site (landing page, experiments, developer pages) into build/site and serve it.
	$(VENV_PYTHON) web/build_site.py --out build/site
	$(VENV_PYTHON) -m http.server --bind 127.0.0.1 --directory build/site $(WEB_PORT)

web-test: ## Run the unit tests of the web app (needs Node.js 22).
	cd apps/experiments && node --test "tests/*.test.mjs"

clean: ## Remove build, test, coverage and documentation outputs.
	rm -rf build dist site htmlcov .coverage .coverage.* coverage.xml
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -f apps/experiments/wheels/fgx-*.whl apps/experiments/wheels/manifest.json
	rm -rf devs/documentation/data
	find devs/documentation/diagrams -name '*.svg' -delete
