# Phase 4: Write Tests

Use this reference when the checkbox changes behavior or explicitly asks for a test.

## Test Expectations

For each touched public or important internal method, prefer:

- one happy-path test
- one corner-case test
- one input, failure, or regression test when relevant

## Test Structure

- Mirror `src/` under `tests/`.
- Reuse the repository's current unittest or pytest patterns.
- Keep each test focused on one behavior.
- Name the scenario clearly enough that the todo file can stay brief.

## Execution Rules

- Run the narrowest useful tests first.
- When practical, confirm the new test would fail before the code change.
- If a test passes unexpectedly, verify that it actually exercises the targeted behavior.
