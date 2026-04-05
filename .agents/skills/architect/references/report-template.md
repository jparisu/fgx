# Architect Report Template

Use this template when drafting or updating `CURRENT_TASK.md`.
Keep it concise and replace placeholders with repository-relative paths and concrete names.

## Suggested Sections

### Task

- Goal:
- Requested behavior:
- Constraints:

### Current State

- Relevant existing code:
- Relevant docs/designs:
- Worktree notes:

### Reuse And Generalization

- Reusable classes/modules:
- Shared or generic abstractions to extract or introduce:
- Duplication to avoid:

### Proposed Design

- Main idea:
- Design pattern, if any:
- New responsibilities:
- Interaction summary:

### Planned Changes

- Source paths to touch:
- Test paths to touch:
- Docs paths to touch:
- Design artifact paths to create or update:

### Validation

- Tests to add or update:
- Commands or checks to run:

### Risks And Questions

- Risks:
- Open questions:

## Design Artifact Expectations

For important features, pair the report with focused files in `devs/`:

- `devs/<feature-slug>.md` for rationale and decisions
- `devs/<feature-slug>-class.puml` for structure
- `devs/<feature-slug>-sequence.puml` for behavior

Reference those files from `CURRENT_TASK.md` so implementation agents can find them quickly.
