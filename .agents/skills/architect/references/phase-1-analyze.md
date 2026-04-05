# Phase 1: Analyze And Design

Use this phase when the request introduces a new feature, submodule, class family, workflow, or any change that could benefit from reuse-aware planning.

## Goals

- Understand the user-facing behavior and internal interfaces.
- Inspect current library patterns before proposing new code.
- Identify reusable classes, helpers, or abstractions.
- Decide whether the task needs lightweight planning or a fuller design pass.

## Read First

- `AGENTS.md`
- `CONTRIBUTING.md` when present
- The relevant `tasks/<feature-slug>.md` ledger when present
- The touched areas under `src/`, `tests/`, `docs/`, and `devs/`

## Analyze

- Inspect the smallest relevant slice of the current tree.
- Find existing modules that already solve part of the problem.
- Decide whether any shared helper should be reused or extracted.
- Check whether the feature belongs in a current submodule or a new gerund-named one.
- For non-trivial changes, define the design pattern or interaction model explicitly.

## Design Output

Record in `tasks/<feature-slug>.md`:

- problem statement
- public behavior to preserve or add
- relevant existing code to reuse
- files or directories likely to change
- design notes or open questions
- plan mode: `lightweight` or `full`

## When To Add `devs/` Artifacts

Add design notes or PlantUML only when the feature is non-trivial, spans multiple classes, or needs a durable design rationale.
Keep filenames short and feature-specific.
