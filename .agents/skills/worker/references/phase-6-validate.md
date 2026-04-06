# Phase 6: Validate

Use this reference before marking a checkbox done.

## Validation Order

Prefer the narrowest check that proves the checkbox is complete:

1. Focused tests for the touched module or behavior
2. Focused lint, format, or type checks for touched files
3. Broader repository commands only when the scope justifies them

Common commands:

- `pytest tests/<path> -q`
- `make test TEST_ARGS="-k <pattern> -q"`
- `make lint`
- `make precommit PRE_COMMIT_ARGS="--files <path>"`

## Fix Classification

### Basic

- formatting
- spelling
- short docstring cleanup
- local lint fixes

Apply the fix and re-run the affected check.

### Intermediate

- small import or typing fixes
- small test adjustments
- small bounded code edits that keep the same design

Apply the fix, keep the todo scope narrow, and re-run the affected check.

### Advanced

- architecture changes
- public behavior changes not described by the checkbox
- cascading fixes across unrelated modules

Stop and ask for approval before continuing.
