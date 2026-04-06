---
name: worker
description: Execute small repo-local development todos in `fgx` from markdown files under `devs/`. Use when Codex should take a specific todo file or discover the first unfinished one in `devs/`, complete one bounded item such as implementing a method, adding a corner-case test, filling docstrings, or making a small validation fix, mark it done, and pause for approval. Also use when the user explicitly asks to continue automatically through the remaining items in the same todo file without stopping between tasks.
---

# Worker

Execute one small `devs/` todo at a time.
Stay narrower than `$architect`: use this skill for bounded implementation, testing, docstring, and cleanup items, not for multi-phase feature development.

## Start Here

1. Read `AGENTS.md`.
2. Read `CONTRIBUTING.md` when it exists.
3. Inspect `git status --short` before trusting the worktree.
4. Read [references/repository-guidance.md](references/repository-guidance.md).
5. Resolve the active todo file:
   - If the user names a markdown file under `devs/`, use it.
   - Otherwise run `python .agents/skills/worker/scripts/find_next_todo.py` and take the first unfinished file it reports.
6. Read the whole todo file before editing code.
7. Read [references/todo-files.md](references/todo-files.md) before choosing the checkbox to execute.

## Modes

- Use approval mode by default: complete exactly one unchecked item, update the markdown file, summarize the validation, and wait for user approval before taking the next item.
- Use continuous mode only when the user says `continue`, `keep going`, `no approval`, or an equivalent instruction. In that mode, keep looping through unchecked items in the same file until blocked or complete.
- Use targeted mode when the user points to a specific checkbox, heading, or file. In that case, do only that requested item unless the user also asks to continue.

## Select The Next Item

- Take the first unchecked checkbox in file order unless the user asked for a specific one.
- Prefer active todo files under `devs/` that mirror the source tree. Ignore `devs/tasks/` archives unless the user explicitly targets them.
- Treat headings as priority boundaries: finish the earliest relevant unchecked item before jumping ahead.
- If the file has no unchecked items, report that it is complete and stop.

## Execute One Todo

1. Restate the checkbox in concrete technical terms.
2. Inspect the touched files under `src/`, `tests/`, `docs/`, `devs/`, `apps/`, and config files as needed.
3. Load only the references needed for the current item:
   - Read [references/phase-4-tests.md](references/phase-4-tests.md) for tests or behavior changes.
   - Read [references/phase-5-implement.md](references/phase-5-implement.md) for code and docstring work.
   - Read [references/phase-6-validate.md](references/phase-6-validate.md) before marking the item done.
   - Read [references/phase-7-closeout.md](references/phase-7-closeout.md) when updating the todo file and deciding whether to continue.
4. Make the smallest edit set that fully satisfies the checkbox.
5. Run the narrowest useful validation first, then broader checks only when justified by the change.
6. Update the todo file immediately after finishing the item.

## Mark Completion

- Mark the completed checkbox as `[x]`.
- Add or update brief notes only when they help another agent resume safely.
- Record validation commands and notable follow-up risks in the same todo file when the format already supports it. If it does not, keep the edit minimal and avoid inventing a heavy ledger structure.
- In approval mode, stop after one completed item and wait for the user before starting the next checkbox.
- In continuous mode, pick the next unchecked item in the same file and repeat.

## Escalate Scope

Pause and ask the user before proceeding if one checkbox expands into:

- a new multi-file feature or public API addition
- a design or architecture change
- a repo-wide rename or structural reorganization
- a task that clearly deserves `tasks/<feature-slug>.md` and `$architect`

## Resources

- Use `scripts/find_next_todo.py` to discover the first unfinished todo file or the first unfinished checkbox inside a specific file.
- Use [references/todo-files.md](references/todo-files.md) for the expected markdown shape and discovery rules.
- Use [assets/templates/todo-template.md](assets/templates/todo-template.md) when the user wants a fresh todo-file template under `devs/`.
