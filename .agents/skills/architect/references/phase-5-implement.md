# Phase 5: Implement Logic

Use this phase to deliver one planned behavior cluster at a time.

## Implementation Loop

- Pick the `Next` or active `In Progress` queue item from the ledger.
- Implement only the minimal logic needed for that item.
- Reuse existing helpers or generic abstractions first.
- Run focused tests after each method or tight group of methods.
- Update the ledger before moving to the next item.

## Design Discipline

- Prefer explicit control flow over clever compression.
- Preserve public behavior outside the requested change.
- Introduce shared helpers only when reuse is real, not speculative.
- If the code suggests a broader architecture change, stop and record it before continuing.

## Completion Signal

Move to the validation phase when the planned queue items for implementation are done and the targeted tests pass.
