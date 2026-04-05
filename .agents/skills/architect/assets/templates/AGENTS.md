# AGENTS.md

## Purpose
This repository contains a Python library developed through long-running Codex-assisted work.

## Project Structure
- Library code lives in `src/`
  - Use gerund-style submodules when adding new packages
  - Keep one class per file by default
- Tests live in `tests/`
  - Mirror the source structure
- Documentation lives in `docs/`
  - Public API docs are generated from docstrings
  - User guides are written in markdown
- Design notes live in `devs/`
  - Use markdown and PlantUML for internal architecture
- Applications live in `apps/`
- Examples and helper assets live in `resources/`
- Configuration lives in `pyproject.toml`
- CI workflows live in `.github/workflows/`

## General Rules
- Preserve public behavior unless the task explicitly changes it
- Reuse existing code and patterns when possible
- Do not introduce new dependencies without approval
- Prefer explicit, typed, readable code
- Avoid broad refactors
- Use repository-relative paths in repo files

## Long Tasks
- Use a feature-specific ledger at `tasks/<feature-slug>.md` as the active task ledger
- Start new ledgers from `tasks/feature-template.md` or the repo's equivalent template
- Keep the ledger brief and current
- Track what is next, in progress, blocked, done, and validated
- Archive completed ledgers under `devs/tasks/`

## Feature Development Policy
1. Understand the affected public and internal interfaces
2. Add a design note if the change is non-trivial
3. Scaffold directories, files, signatures, and docstrings before deeper logic when practical
4. Add or update tests early
5. Implement the minimal required logic
6. Run validation checks
7. Update docs, changelog, and examples when needed
