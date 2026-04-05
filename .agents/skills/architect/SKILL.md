---
name: architect
description: Orchestrate long-running Python library development in `fgx`. Use when Codex must analyze the current library, plan a feature or submodule into `tasks/current-feature.md`, scaffold files and signatures, write tests, implement logic, run validation gates, and update docs or changelog one phase or queue item at a time. Use for multi-file or multi-class work, repo-aligned feature development, or smaller changes that still need a lightweight task plan.
---

# Architect

Run one integrated workflow for planning, implementation, validation, and closeout.
Keep `SKILL.md` lean: load only the reference for the current phase or queue item.

## Start Here

1. Read `AGENTS.md`.
2. Read `CONTRIBUTING.md` when it exists.
3. Read `tasks/current-feature.md` when it exists.
4. If only a legacy `CURRENT_TASK.md` exists, reconcile its active state into `tasks/current-feature.md`.
5. Inspect `git status --short` before trusting the worktree.
6. Read the touched modules under `src/`, `tests/`, `docs/`, `devs/`, `Makefile`, and `pyproject.toml` before planning edits.
7. Load [references/repository-guidance.md](references/repository-guidance.md) for repo conventions, validation commands, and ledger rules.

## Operating Mode

- Use a lightweight plan for small, contained changes.
- Use the full phased flow for multi-file, multi-class, or long-running work.
- Always keep the active task in `tasks/current-feature.md`, even when the plan is lightweight.
- Execute one phase or one queue item at a time, then update the ledger before moving on.

## Phase Map

- Phase 1, analyze and design: read [references/phase-1-analyze.md](references/phase-1-analyze.md)
- Phase 2, plan the ledger: read [references/phase-2-plan-ledger.md](references/phase-2-plan-ledger.md)
- Phase 3, scaffold structure: read [references/phase-3-scaffold.md](references/phase-3-scaffold.md)
- Phase 4, write tests: read [references/phase-4-tests.md](references/phase-4-tests.md)
- Phase 5, implement logic: read [references/phase-5-implement.md](references/phase-5-implement.md)
- Phase 6, validate and review: read [references/phase-6-validate.md](references/phase-6-validate.md)
- Phase 7, update docs and close out: read [references/phase-7-docs-closeout.md](references/phase-7-docs-closeout.md)

## Core Rules

- Reuse existing code and patterns before inventing new abstractions.
- Keep submodules in gerund form and one class per file by default.
- Prefer explicit, typed, readable code and avoid broad refactors.
- Use design notes in `devs/` only when the feature is non-trivial.
- Mirror `src/` under `tests/`, update docs when behavior changes, and keep changelog or examples in sync when needed.
- Use the templates in `assets/templates/` only when the repository is missing an AGENTS file or a task ledger.

## Ledger Discipline

- Keep `tasks/current-feature.md` brief, current, and resumable by another agent.
- Track `Next`, `In Progress`, `Queue`, `Done`, `Blocked`, validation results, and follow-up docs.
- Decompose large features into small executable tasks before scaffolding or implementation.
- Archive the completed ledger into `devs/tasks/` only after validation is clean and the user approves closure.
