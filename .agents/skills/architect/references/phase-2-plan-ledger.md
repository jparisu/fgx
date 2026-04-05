# Phase 2: Plan The Ledger

Use this phase after analysis and before scaffolding or implementation.
The output is a small executable queue in `tasks/<feature-slug>.md`.

## Planning Rules

- Break large features into small tasks that can be completed and validated independently.
- Prefer queue items that represent one concrete outcome, not a vague area of work.
- Keep only one `Next` item at a time.
- Move finished items to `Done` immediately.
- Mark uncertain or external dependencies in `Blocked`.

## Lightweight Plan

Use a lightweight plan when the change is small and local.
Typical lightweight queues contain three to five items:

- inspect and confirm reuse path
- add or update tests
- implement the bounded change
- run targeted validation
- update docs only if needed

## Full Plan

Use the full plan for multi-file, multi-class, or long-running work.
Include tasks for:

- design or design-note creation
- scaffolding
- test authoring
- implementation clusters
- validation gates
- documentation, changelog, and examples

## Ledger Quality

Each queue item should be:

- specific
- executable without more planning
- narrow enough for one focused implementation pass
- traceable to the files or methods it touches

Use `tasks/feature-template.md` when the repository already provides it.
Use `assets/templates/feature-template.md` only as a fallback when the repository has no task-ledger template.
