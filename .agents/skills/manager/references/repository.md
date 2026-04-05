# fgx Repository Reference

Use this reference when managing repository-wide changes in `fgx`.
Treat it as a concise map of the repo plus the contribution rules most likely to matter during structural work.

## Identity

- Package name: `fgx`
- Purpose: machine learning model agnostic post-hoc tools
- Python requirement: `>=3.12`
- Packaging: setuptools `src/` layout with `fgx*` packages discovered from `src`

## Top-Level Layout

- `src/`: library code
- `tests/`: test code
- `docs/`: public documentation
- `devs/`: internal design docs and diagrams
- `apps/`: runnable applications
- `resources/`: user helpers and examples
- `.github/workflows/`: CI workflows
- `.agents/skills/`: repo-local skills
- `pyproject.toml`: project and tool configuration
- `mkdocs.yml`: docs site navigation and build config
- `CHANGELOG.md`: user-visible history

## Source Layout

- Package root: `src/fgx/`
- Add subpackages under `src/fgx/` using gerund-style names when they are created
- Mirror the library layout under `tests/`
- Keep public-facing documentation in `docs/`
- Keep internal design notes and diagrams in `devs/`

## Naming And Structure Rules

Rules summarized from `AGENTS.md` and `CONTRIBUTING.md`:

- Preserve public behavior.
- Reuse existing code and patterns when possible.
- Do not introduce new dependencies.
- Prefer explicit, typed, readable code.
- Avoid refactors unless the user explicitly asks for them.
- Name submodules with gerunds.
- Keep one class per file by default.
- Keep shared helpers under `shared/` when such helpers are introduced.
- Add Google-style docstrings to files, classes, and functions when touching Python code.
- Keep full type hints on function parameters and return values.

## Tests And Docs

- Mirror `src/` structure under `tests/` when adding or moving tests.
- Keep public API and user-facing docs in `docs/`.
- Keep internal design notes and PlantUML diagrams in `devs/`.
- Build docs from code docstrings plus markdown content in `docs/`.
- Update `CHANGELOG.md` for user-visible structural changes.

## Tooling And Validation

Primary tooling declared in `pyproject.toml`:

- `pytest`
- `ruff`
- `mypy`
- `codespell`
- `mkdocs`

Typical manager validation targets:

- Import paths still resolve after moves or renames.
- Tests and docs paths still match the new structure.
- `pyproject.toml`, `mkdocs.yml`, and CI workflows still point at valid paths.
- Repo-local skills keep valid `SKILL.md` frontmatter and agent metadata.

## Long-Task Guidance

- Check `tasks/` for the relevant `tasks/<feature-slug>.md` ledger before starting large shared work.
- Start new ledgers from `tasks/feature-template.md` when one is needed.
- Keep the ledger brief and updated only when the task is truly long-running or multi-agent.
- Move completed long-task notes to `devs/tasks/` when that process is being used.

## Manager Mindset

When in doubt, act as a repository steward:

- Prefer coordinated renames and path updates over code redesign.
- Make the smallest set of edits that restores consistency everywhere.
- Treat config, docs, tests, and skills as first-class parts of the repo, not afterthoughts.
