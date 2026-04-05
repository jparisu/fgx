# Phase 3: Scaffold Structure

Use this phase when the plan calls for new directories, files, classes, method signatures, or docstrings.

## Create Structure First

- Create directories and files before filling in business logic.
- Keep one class per file by default.
- Add file docstrings, class docstrings, method signatures, and method docstrings.
- Keep type hints explicit from the start.
- Keep new submodule names in gerund form.

## Scope

Scaffolding may include:

- package directories and `__init__.py` files
- new class files
- public method signatures
- placeholder return types or minimal stubs
- test file shells that mirror the source layout

## Rules

- Do not mix broad logic implementation into scaffolding.
- Reuse existing import and package patterns.
- Update the ledger with the new files created and the next queue item.
- If scaffolding unexpectedly requires a design change, return to Phase 1 or 2 before continuing.
