# Contributing to fgx

Thanks for helping. Bug reports, fixes, docs and new techniques are all welcome.
Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## Set up

```bash
git clone https://github.com/jparisu/fgx.git
cd fgx
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
pre-commit install
```

On Linux and macOS, `make install` creates `.venv` and installs fgx into it.

## Everyday commands

The `make` targets run the tools of `.venv`; `make help` lists them.

| Command | What it does |
|---------|--------------|
| `make install` | Create `.venv` if needed (`make venv` does only that) and install fgx in editable mode with every development extra. |
| `make test` | Run the test suite; `make test TEST_ARGS=tests/fgx/coring` runs part of it. |
| `make coverage` | Run the tests with the coverage report; fails under 85 %. |
| `make lint` | Ruff (style, complexity, docstrings), format check, mypy and codespell, with the versions installed in `.venv`. |
| `make format` | Apply ruff fixes and formatting. |
| `make precommit` | Run every pre-commit hook on all files, with the tool versions pinned in `.pre-commit-config.yaml` (CI runs the same hooks). |
| `make docs` | Build the documentation into `site/`; warnings fail. |
| `make serve-docs` | Preview the documentation at `http://127.0.0.1:8000`. |
| `make docs-check` | Run every code example of the documentation. |
| `make docs-figures` | Regenerate the figures of the documentation in `docs/images/`. |
| `make build` | Build the sdist and the wheel into `dist/`. |
| `make experiments` | Build a fresh wheel and serve the web app at `http://127.0.0.1:8000`. |
| `make examples` | Run every example of `examples/` and compute the figures of the developer pages; fails if one breaks. |
| `make devdocs` | Generate the data of the developer pages and serve them at `http://127.0.0.1:8000`. |
| `make diagrams` | Render the PlantUML diagrams of the developer pages (downloads PlantUML once; needs Java and Graphviz). |
| `make web` | Build the whole site (landing page, web app, developer pages) and serve it at `http://127.0.0.1:8000`. |
| `make web-test` | Run the unit tests of the web app (needs Node.js 22). |
| `make clean` | Remove build, test, coverage and documentation outputs. |

## Pull requests

1. Open an issue first for large changes, so we can agree on the design.
2. Keep each pull request focused on one change.
3. Add or update tests for every behavior change.
4. Update the user docs in `docs/` when behavior changes,
   and check them with `make docs` and `make docs-check`.
5. Add an entry to `CHANGELOG.md` under "Unreleased".
6. Make sure `make precommit` and `make test` pass.

Every pull request gets previews for review:

- **Documentation:** Read the Docs builds the docs of the pull request; its check links to them.
- **Web app and developer pages:** the "Web app" workflow publishes the site of `web/`, built from the pull request,
  at `https://jparisu.github.io/fgx/pr-preview/pr-<number>/`: the web app at `experiments/`, the developer
  pages at `devs/`. A comment on the pull request links it, and closing the pull request removes it.
  Pull requests from forks get no preview; use the `web-app` artifact instead.
- **Artifacts:** the CI workflow uploads the wheel and the sdist (`dist`) and the built docs (`docs-site`);
  the "Web app" workflow uploads the site (`web-app`). To open the site, unzip it,
  run `python -m http.server 8000 --directory <folder>` and open `http://localhost:8000`.

## Project layout

| Path | Content |
|------|---------|
| `src/fgx/` | Library code. |
| `tests/` | Unit tests mirror `src/`; `tests/integration/` holds cross-module tests; `tests/manual/` holds notebooks for visual checks. |
| `examples/` | Runnable examples that mirror `src/`, and the data of the interactive figures of the developer pages; CI runs them all. |
| `docs/` | User documentation (MkDocs, hosted on Read the Docs). |
| `apps/` | Runnables: the web app in `apps/experiments/` (static page that runs fgx in the browser with Pyodide), and `apps/rebuild_bike_sharing.py`, which rebuilds the bundled bike-sharing file. |
| `devs/documentation/` | Developer pages: generated from the code, with the class and sequence diagrams (PlantUML) in `diagrams/`. |
| `web/` | Landing page of the GitHub Pages site; it links the web app and the developer pages. |
| `resources/` | The paper notebook, its figures and its pinned environment. |

## Code conventions

- **Packages** are named with gerunds: `mathing`, `explaining`, `visualizing`.
- **One class per file.** A file that defines a class has the same `CamelCase` name as the class.
- **Shared helpers** of a package live in `_shared.py`. Shared modules without a class use `snake_case` names.
- **Functions and methods** use `snake_case`. Protected names start with `_`, private names with `__`.
- **Type hints** everywhere; `mypy --strict` must pass.
- **Docstrings** in Google style on every public module, class, method and function.
  When code implements an equation of the paper, the docstring cites it (for example "paper Eq. (7)").
- **Complexity**: ruff enforces a maximum McCabe complexity of 10 per function.
- **Randomness**: never call `numpy.random` or `random` directly.
  Take an `rng: RandomGenerator | int | None = None` argument and resolve it with
  `fgx.mathing.randoming.resolve_rng`, so every result can be reproduced with a seed.
- **Optional dependencies**: plotly and Pillow are optional.
  Import them only inside the code paths that need them.

## Tests

- Unit tests mirror the `src/` tree: `src/fgx/a/B.py` is tested in `tests/fgx/a/test_b.py`.
- Each public method gets at least two normal-case tests, one edge-case test and one error-case test.
- Code that implements a paper equation also gets a test against an independent NumPy formula.
- Tests that need plotly carry the `plotly` marker, so the core install can run without it.
  Tests of the image helpers carry the `image` marker.

## Releases

1. Move the "Unreleased" entries of `CHANGELOG.md` under the new version.
2. Bump the version in `pyproject.toml`, `src/fgx/_version.py` and `CITATION.cff`,
   and set `date-released` in `CITATION.cff` to the release date.
3. Tag the commit as `vX.Y.Z` and push the tag.
   The release workflow checks that the three versions match the tag,
   builds the package, tests the installed wheel and attaches it to a GitHub release.

## AI-assisted contributions

You may use AI tools, but you are responsible for every line you submit:
review it, test it, and make sure you have the right to contribute it.
