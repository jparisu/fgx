# AGENTS.md

## Purpose
This repository contains a Python library for machine learning model agnostic post-hoc tools.

## Project structure
- Library code lives in `src/`
    - Submodules are calling by gerunds (e.g. `utilizing/`)
    - One class per file by default
- Tests live in `tests/`
    - Unittest follows same directory structure as `src/`
- Documentation lives in `docs/`
    - Public API docs are generated from docstrings in `src/`
    - User guides and other public-facing documentation are written in markdown in `docs/`
- Design lives in `devs/`
    - Internal design docs live in markdown files and diagrams should use plantuml
- Applications and runnables live in `apps/`
- User helpers live in `resources/`
- Configuration is defined in `pyproject.toml`
- CI workflows live in `.github/workflows/`

## General rules
Rules for code agents to follow. If a rule must be broken, ask for explicit permission:
- Preserve public behavior
- Re-utilize existing code and patterns when possible
- Do not introduce new dependencies
- Prefer explicit, typed, readable code
- Avoid refactors
- Do not write absolute filesystem paths in repository files; use paths relative to the repository root

## Long Tasks
To work with long multi-agent tasks, use a feature-specific ledger at `tasks/<feature-slug>.md` as the source of truth.
The task ledger must be kept up to date, brief and concise.
Before starting a new task, check `tasks/` for the relevant feature ledger, because the project may be in an unstable state.
When a new ledger is needed, copy `tasks/feature-template.md` to `tasks/<feature-slug>.md` and fill it in for the active work.

Once finished, the task ledger may be moved to `devs/tasks/` as a design doc, with the feature name and a time update to keep track of the project history.

## New Feature Development policy
1. understand the affected public and internal interfaces
2. add design doc if the change is non-trivial
3. create directories, files and signatures before implementing logic
4. add or update tests first when practical
5. implement the minimal code required
6. run validation checks
7. update user-facing docs and changelog

## Agents policy
Skills may be available under .agents/skills. All skills must obey this AGENTS.md file.
