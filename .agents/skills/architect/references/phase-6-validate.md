# Phase 6: Validate And Review

Use this phase after implementation and before closure.

## Validation Order

Prefer this order unless the task is intentionally narrower:

1. `make lint`
2. `make test`
3. `make docs`
4. `make build-check`
5. `make precommit`

You may run `make check` before `make precommit`, but do not treat it as a replacement for `make precommit`.

## Fix Classification

### Basic

- formatting
- spelling
- simple lint cleanup
- short docstring or comment fixes

Apply the fix and re-run the affected check.

### Intermediate

- import cleanup
- type hint corrections
- small local code changes that keep the same design
- bounded doc updates tied to the behavior

Apply the fix, record it in the ledger, and re-run the affected check.

### Advanced

- architectural rewrites
- module reorganizations
- behavior-changing fixes
- work that feels like new development rather than validation

Stop and ask for approval before making these changes.

## Ledger Update

Record:

- commands run
- pass or fail status
- fixes applied
- remaining risks
- unresolved advanced issues
