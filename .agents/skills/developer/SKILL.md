---
name: developer
description: Implement planned features and targeted code changes in `fgx`. Use when Codex must develop a new feature, module, class, or subfeature from the Architect plan in `CURRENT_TASK.md`, or when Codex must make a smaller implementation change such as adding tests, filling in an existing skeleton, or adjusting a contained behavior while preserving repository conventions, staged approvals, and Makefile-based test validation.
---

# Developer

## Overview

Implement feature work in `fgx` with a staged, test-driven loop that keeps the repository stable and the task record current.
Treat `CURRENT_TASK.md` as the source of truth when an Architect report exists, and keep future agents informed through concise checkpoint updates.

## Start Here

1. Read `AGENTS.md`.
2. Read `CONTRIBUTING.md`.
3. Read `CURRENT_TASK.md` if it exists.
4. Read the relevant design notes in `devs/` if the Architect created them.
5. Inspect `git status --short` before editing. The repository may already be mid-task.
6. Inspect the actual touched files under `src/`, `tests/`, `docs/`, and `devs/` before planning implementation details.

## Follow The Architect First

- Treat the Architect report as the implementation contract for feature work.
- Reuse the classes, shared helpers, and generic abstractions identified there before adding new code.
- Respect any subfeature split defined in `CURRENT_TASK.md`. If the task is divided, implement only the assigned subfeature and update the report without overwriting unrelated work.
- If no Architect report exists and the task is small, proceed with a minimal scoped implementation plan and record it in `CURRENT_TASK.md` once the work becomes multi-step or shared.

## Use Two Modes

### Full Feature Mode

Use this mode when adding a new feature, module, class family, or submodule.
Follow the full staged loop below.

### Small Change Mode

Use this mode for contained edits such as:

- Completing a small implementation in an existing file
- Adding or fixing tests
- Adjusting a well-bounded behavior
- Updating docstrings or public docs that accompany a small code change

Still read the current task context first.
You may compress the loop for very small changes, but keep the same discipline: understand scope, update tests, validate through the Makefile, update `CURRENT_TASK.md` if the task is shared or long-running, and ask before crossing a requested approval gate.

## Full Feature Loop

### 1. Read Designs And Understand Scope

- Read `CURRENT_TASK.md` and any linked files in `devs/`.
- Identify the exact paths, classes, methods, and tests expected by the plan.
- Confirm which reusable or generic abstractions must be used or extended.

### 2. Create Directory Structure And Files

- Create the required directories and files first.
- Keep the repository conventions: gerund-style submodules, one class per file by default, full typing, and Google-style docstrings.

### 3. Write Skeletons Before Logic

- Add file-level docstrings, class definitions, method signatures, and method docstrings before implementation.
- Keep the methods unimplemented or minimally stubbed as appropriate.
- Avoid mixing structural creation with finished business logic during this phase.

### 4. Check Existing Tests Still Pass

- Run the relevant pytest flow through the Makefile.
- Prefer `make test` and pass a focused `TEST_ARGS` value when the scope is narrow.
- Confirm that the skeleton phase has not broken the existing suite unexpectedly.

### 4.1 Report And Ask Approval

- Update `CURRENT_TASK.md` with what was scaffolded, what remains, and any issues found.
- Use [references/checkpoint-template.md](references/checkpoint-template.md) to keep the report concise.
- Stop and ask the user for approval before moving to test authoring and implementation.

### 5. Create The Test Structure

- Mirror the `src/` structure under `tests/`.
- Create the target test files before writing detailed assertions.

### 6. Write The Tests

- Write tests before implementing the feature logic.
- For each method, add at least:
  - one standard behavior test
  - one corner case test
  - one error case test
- Give every test a brief description of what it verifies.
- Add concise comments in each test so setup, action, and expected behavior are easy to follow.
- Reuse existing test patterns from the repository when possible.

### 7. Confirm The New Tests Fail

- Run the relevant pytest flow through the Makefile after the tests are written.
- The expected state here is failing tests for the not-yet-implemented behavior.
- If tests pass unexpectedly, verify that they really exercise the intended behavior.

### 7.1 Report And Ask Approval

- Update `CURRENT_TASK.md` with the created tests, current failures, and the next implementation order.
- Stop and ask the user for approval before implementing feature logic.

### 8. Implement Method By Method

- Implement the feature incrementally.
- After each method or small cluster of tightly coupled methods, run the relevant tests through the Makefile.
- Keep changes minimal and aligned with the Architect plan.
- Reuse or introduce generic helpers only when the task design calls for them and the abstraction clearly helps future features.

### 9. Review, Comment, And Document Internals

- Review the finished code for readability, typing, and consistency.
- Add concise comments only where the intent is not self-evident.
- Complete or refine docstrings as needed.

### 10. Add Public Documentation If Needed

- Update user-facing docs in `docs/` when the feature changes public behavior, public API, or supported workflows.
- Keep internal design notes in `devs/`.

### 10.1 Final Report And Closure Approval

- Update `CURRENT_TASK.md` with:
  - implemented paths
  - validation performed
  - docs updated
  - remaining limitations or future improvements
- Ask the user for approval before closing the task record.
- When approved, move `CURRENT_TASK.md` into `devs/` or `devs/tasks/` using a feature-specific name.

## Testing And Validation Rules

- Use the Makefile for pytest execution instead of calling `pytest` directly.
- Prefer `make test` with scoped `TEST_ARGS` during incremental work.
- Run broader validation when the feature is complete and the scope justifies it.
- Treat unexpected unrelated failures as shared-task signals and report them in `CURRENT_TASK.md` rather than silently working around them.

## Reporting Rules

- Keep `CURRENT_TASK.md` concise, current, and implementation-focused.
- Update it at each mandatory checkpoint and whenever you discover scope drift, shared risks, or blocked dependencies.
- Leave enough detail for another developer agent to resume the task safely.

## Implementation Rules

- Preserve public behavior except for the requested feature change.
- Prefer explicit, typed, readable code over compact clever code.
- Reuse existing code first, especially any generic classes or shared helpers identified by the Architect.
- Avoid broad refactors unless the Architect plan or the user explicitly requires them.
- Mirror code structure under `tests/`.
- Keep documentation synchronized with the implemented behavior.
