# Repository Guidance

Use this reference before any phase work.
It condenses the repo rules, commands, and task-ledger behavior that the active skill depends on.

## Repository Shape

- Library code lives in `src/`.
- Tests live in `tests/` and mirror the source layout.
- Public docs live in `docs/`.
- Internal design notes and PlantUML diagrams live in `devs/`.
- Applications live in `apps/`.
- User helpers and examples live in `resources/`.
- CI configuration lives in `.github/workflows/`.

## Coding Conventions

- Preserve public behavior unless the task explicitly changes it.
- Reuse current code and patterns before adding new abstractions.
- Do not add new dependencies.
- Prefer explicit, typed, readable code.
- Avoid broad refactors.
- Name submodules with gerunds.
- Keep one class per file by default.
- Add Google-style docstrings to touched Python files, classes, and functions.
- Use repository-relative paths in repo files.

## Validation Commands

Prefer the real repository commands instead of ad hoc equivalents:

- `make lint`
- `make test`
- `make docs`
- `make build-check`
- `make check`
- `make precommit`

Useful scoped forms:

- `make test TEST_ARGS="-k <pattern> -q"`
- `make docs DOCS_ARGS="--strict --verbose"`
- `make precommit PRE_COMMIT_ARGS="--files <path>"`

## Task Ledger Rules

- Preferred active ledger: `tasks/current-feature.md`
- Legacy compatibility: if `CURRENT_TASK.md` exists, read it first and merge the active state into the task ledger before continuing.
- Keep the ledger concise and current enough for another agent to resume safely.
- Track:
  - goal and scope
  - reuse notes and design choices
  - next item
  - in-progress item
  - queued tasks
  - completed tasks
  - blocked items or open questions
  - validation log
  - docs, changelog, and example updates
- Archive completed ledgers under `devs/tasks/`.

## Template Files

Use these only when needed:

- `assets/templates/current-feature.md`
- `assets/templates/AGENTS.md`

Prefer adapting the current repo guidance over replacing it.
