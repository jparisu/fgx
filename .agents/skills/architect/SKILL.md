---
name: architect
description: Plan repository-aligned feature architecture for `fgx`. Use when Codex must add or extend a feature, module, class, workflow, or package in this repository and first needs to inspect the current library state, identify reusable or generic abstractions, choose suitable design patterns, map the files to touch, and prepare `CURRENT_TASK.md` plus PlantUML-backed design notes under `devs/` for downstream implementation agents.
---

# Architect

## Overview

Plan feature additions for `fgx` by grounding every proposal in the current repository state.
Leave downstream agents with a concise, actionable architecture report, not just ideas.

## Start Here

1. Read `AGENTS.md`.
2. Read `CONTRIBUTING.md`.
3. Read `CURRENT_TASK.md` if it exists. If it does not exist, create it only when you are ready to write the report.
4. Inspect `git status --short` before trusting the tree. This repository may be mid-migration or otherwise unstable.
5. Inspect the actual affected areas on disk before proposing changes. Main code lives in `src/fgx/`.
6. Rebuild context from the current tree and current task files, not from memory or stale assumptions.

## Define The Architectural Scope

- Identify the user goal, the expected public behavior, and the internal interfaces likely to change.
- Find the smallest viable change set that satisfies the request without broad refactors.
- Check how the feature fits the existing package layout, naming conventions, and class boundaries.
- Treat `devs/` as the home for internal designs and rationale.

## Reuse First

- Reuse existing classes, helpers, and module patterns before proposing new feature-specific code.
- If multiple features would benefit from the same concept, prefer a generic abstraction over one-off duplication.
- If the right abstraction does not exist, plan or create a generic class or shared helper first, then build feature-specific code on top of it.
- Favor explicit names, typed interfaces, and readable responsibilities over clever indirection.
- Keep one class per file by default and keep new submodule names in gerund form.

## Use Design Patterns Intentionally

- Use a known design pattern when it simplifies extension or reuse.
- Name the pattern explicitly in the report and explain why it fits the current codebase.
- Prefer patterns that match the repository's stated values: Strategy, Factory, Template Method, Adapter, Builder, Registry, and composition-oriented designs are common good fits.
- Do not add abstraction for its own sake. If a simple explicit structure is enough, say so.

## Write The Architecture Report

Update `CURRENT_TASK.md` with a concise report that future agents can implement from directly.
Use [references/report-template.md](references/report-template.md) when you need a concrete structure.

The report should answer:

- What will be added or changed.
- What already exists and can be reused.
- Which generic abstractions should be reused, extracted, or introduced.
- Which files or directories must change.
- Which design pattern or interaction model will be used.
- Which tests, docs, and validation steps must accompany the implementation.
- Which open questions or risks remain.

Keep `CURRENT_TASK.md` brief and current. It is a handoff artifact for future agents, not a long essay.

## Produce Design Artifacts

- For important features, create or update design notes in `devs/`.
- Keep structural design in PlantUML class diagrams.
- Keep runtime collaboration or request flow in PlantUML sequence diagrams.
- Keep the diagrams focused on the changed responsibilities and important interactions only.
- Reference every created design artifact from `CURRENT_TASK.md`.

Recommended filenames:

- `devs/<feature-slug>.md`
- `devs/<feature-slug>-class.puml`
- `devs/<feature-slug>-sequence.puml`

## Handoff Cleanly

- Leave exact paths, named abstractions, and a clear implementation order.
- Point out any candidate code that should move into shared or generic modules such as `shared/` when reuse justifies it.
- Call out any expected migrations, compatibility constraints, or partial-worktree risks.
- Make it obvious which steps are planning only and which are safe to implement immediately.

## Finish The Task Record

- Keep `CURRENT_TASK.md` in place while the task is active so future agents can continue from it.
- When the task is complete, rename and move `CURRENT_TASK.md` into `devs/` or `devs/tasks/` if that task archive flow is being used.
- Preserve a short historical record instead of deleting the plan.
