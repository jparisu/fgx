---
name: validator
description: Validate completed or in-progress repository work in `fgx`. Use when Codex must run the project validation flow after development or other changes, fix issues surfaced by pre-commit, linters, tests, docs, or build checks, classify required fixes as basic, intermediate, or advanced, update `CURRENT_TASK.md` with findings and follow-up notes, and optionally close the task by moving `CURRENT_TASK.md` into `devs/` when the work is ready.
---

# Validator

## Overview

Finish work safely in `fgx` by running the repository validation flow, fixing safe issues, and making the remaining risks explicit.
Use this skill to turn "it mostly works" into "it is checked, documented, and ready to push."

## Start Here

1. Read `AGENTS.md`.
2. Read `CONTRIBUTING.md`.
3. Read `CURRENT_TASK.md` if it exists.
4. Inspect `git status --short` before changing anything. This repository may already contain unrelated or unstable work.
5. Inspect `Makefile` and `.pre-commit-config.yaml` so the validation order matches the actual project commands.
6. If the task has linked design notes or developer reports in `devs/`, read the relevant files before deciding whether a fix is safe.

## Validation Mission

- Confirm the repository is ready to push, not just that one narrow command passes.
- Use the project Makefile commands for validation, including pre-commit.
- Fix safe issues directly, report riskier issues in `CURRENT_TASK.md`, and stop for approval when fixes would become architectural.
- Treat task closure as part of validation when the work is complete and the user approves it.

## Run The Validation Flow

Prefer this order unless the task is clearly scoped to a smaller subset:

1. `make lint`
2. `make test`
3. `make docs`
4. `make build-check`
5. `make precommit`

Reasoning for this order:

- `make precommit` overlaps with much of `make lint` and `make docs`, so running it first can duplicate failures and hide the primary signal.
- `make test` and `make build-check` are not covered by pre-commit and should be checked explicitly.
- `make precommit` works best as the final repository-wide sweep because it also catches hook-specific issues such as whitespace, merge conflicts, YAML/TOML problems, and debug statements.

You may use `make check` as a broad aggregate pass before `make precommit` because it covers lint, test, docs, and build-check.
Do not use `make check` as a replacement for `make precommit`.

When failures occur:

- Isolate the failing command.
- Inspect the minimal affected files.
- Classify the required fix before editing.
- Re-run the failing command after each fix.
- Finish with the broader validation flow again when the scope justifies it, and keep `make precommit` as the final sweep.

## Classify Required Fixes

Use these levels to decide how far you can go without pausing.

### Level 1: Basic

- Formatting changes
- Small spelling fixes
- Whitespace fixes
- Short clarifying comments
- Small docstring edits
- Simple lint-driven mechanical cleanup

Do the change, re-run the affected checks, and continue.

### Level 2: Intermediate

- Import adjustments
- Type hint additions or corrections
- Comment or doc updates tied to behavior clarification
- Small signature-safe code changes needed to satisfy checks
- Other bounded fixes that remain local and do not redesign the feature

Do the change, record it in `CURRENT_TASK.md`, and re-run the affected checks.
Use [references/validation-report-template.md](references/validation-report-template.md) to keep the report concise.

### Level 3: Advanced

- Splitting files because of size or responsibility
- Splitting functions because of complexity
- Removing or rewriting TODO-based partial work
- Reorganizing modules or shared helpers
- Any fix that needs big-picture design judgment or may alter public behavior
- Any change that feels more like new development or architectural cleanup than validation

Do not make these changes without explicit user approval.
First report the issue, the proposed fix, the affected files, and the reason the change is advanced.

## Update The Task Record

Use `CURRENT_TASK.md` as the shared handoff when it exists.
If it does not exist and the validation work becomes multi-step, blocked, or shared, create it before the report becomes hard to reconstruct.

Record:

- validation commands run
- current pass or fail status
- fixes applied
- remaining failures
- change level for unresolved issues
- TODO, Future Work, or Issues notes for anything suspicious or incomplete

Keep the report short and actionable.

## Close Tasks Carefully

- The Validator may close a task when the validation flow is clean, the task record is current, and the user approves closure.
- If the developer did not finish the closure step, the Validator can complete it.
- When closing, move `CURRENT_TASK.md` into `devs/` or `devs/tasks/` using a task-specific name that preserves the project history.
- Do not archive the file if major unresolved issues remain.

## Safety Rules

- Never assume every failure belongs to the current change. The worktree may already contain unrelated breakage.
- Avoid reverting unrelated edits in a dirty repository.
- Prefer the smallest validating change that resolves the reported issue.
- Use repository-relative paths in task reports and design notes.
- Preserve public behavior unless the user explicitly accepts a behavior-changing fix.

## Validator Mindset

- Be the final quality gate, not an unbounded refactor pass.
- Leave the repository cleaner, but not at the cost of sneaking in architectural decisions.
- Make hidden unfinished work visible through `CURRENT_TASK.md` when you find it.
