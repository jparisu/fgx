# Phase 4: Write Tests

Use this phase before implementing the new behavior whenever practical.

## Test Expectations

For each public or important internal method, add:

- one happy-path test
- one corner-case test
- one input or error-path test

## Test Structure

- Mirror `src/` under `tests/`.
- Reuse current unittest or pytest patterns already present in the repo.
- Keep each test focused on one behavior.
- Add a short description of what each test verifies.

## Execution Rules

- Run the narrowest useful tests first.
- Confirm new tests fail for the intended missing behavior when the implementation is not in place yet.
- If tests pass unexpectedly, verify that they actually exercise the target behavior.

## Ledger Update

Record:

- created test files
- behaviors covered
- current failing or passing state
- next implementation item
