# Repository Guidance

Use this reference before executing any checkbox.
Keep the work small, explicit, and aligned with the repository rules.

## Repository Shape

- Library code lives in `src/`.
- Tests live in `tests/` and mirror the source layout.
- Public docs live in `docs/`.
- Internal design notes and task markdown live in `devs/`.
- Applications live in `apps/`.
- User helpers and examples live in `resources/`.
- CI configuration lives in `.github/workflows/`.

## Coding Conventions

- Preserve public behavior unless the checkbox explicitly changes it.
- Reuse current code and patterns before adding new abstractions.
- Do not add new dependencies.
- Prefer explicit, typed, readable code.
- Avoid broad refactors.
- Keep submodule names in gerund form.
- Keep one class per file by default.
- Add or maintain Google-style docstrings in touched Python files.
- Use repository-relative paths in repository files.

## Validation Commands

Prefer repository commands over ad hoc equivalents:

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

## Worker Boundary

- Use `worker` for one bounded checkbox at a time.
- Use `$architect` when the checkbox grows into a feature plan, a multi-phase effort, or a new ledger in `tasks/`.
- Use `$manager` when the work is primarily structural or repository-wide.
