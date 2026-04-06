# Todo Files

Use this reference to locate, read, and update markdown todo files under `devs/`.

## Discovery Rules

- If the user names a file, use it.
- Otherwise run `python .agents/skills/worker/scripts/find_next_todo.py`.
- Search only `devs/**/*.md` by default.
- Skip `devs/tasks/` unless the user explicitly asks to work from archived task files.
- Treat the first unchecked checkbox in file order as the next item.

## Recommended Shape

Favor a lightweight markdown file that mirrors the source tree, for example:

- `devs/mathing/distributing/HistogramDistribution.md`
- `devs/visualizing/SomeView.md`

Use checkboxes for executable items:

```md
# HistogramDistribution

## Context
- Touches `src/...` and `tests/...`

## Todo
- [ ] Implement `sample_weighted()`
- [ ] Add a corner-case test for empty weights
- [ ] Fill the class docstring

## Notes
- Keep compatibility with the existing public API.

## Validation
- [ ] `pytest tests/... -q`
```

The skill must stay flexible:

- Accept files that do not use this exact section layout.
- Use the first unchecked `- [ ]` item even if the file structure differs.
- Keep edits minimal when the file uses a simpler style.

## Completion Rules

- Mark a finished task as `[x]`.
- Keep the original wording unless a brief clarification is needed.
- Add concise notes only when they materially help the next agent.
- Do not reorder the remaining unchecked items unless the user asks for reprioritization.

## Approval Rules

- In default mode, stop after one checkbox is complete.
- In continuous mode, continue through the same file until blocked or until no unchecked items remain.
- If a checkbox is ambiguous or too large, leave it unchecked, record the issue if the file has a notes area, and ask the user how to proceed.
