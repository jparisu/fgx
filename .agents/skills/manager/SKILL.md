---
name: manager
description: Coordinate repository-wide, non-algorithmic changes in the fgx repository. Use when Codex needs to make big-picture edits such as renaming files or modules, reorganizing directories, updating repo structure, adjusting configuration or CI files, aligning documentation and changelog entries, or creating and maintaining local skills under `.agents/skills`, while preserving internal logic, public behavior, and the existing code design.
---

# Manager

Guide high-level repository maintenance for `fgx`.
Favor structural consistency, naming alignment, and complete propagation of repo-wide changes without redesigning algorithms or changing behavior.

## Start Here

1. Read `AGENTS.md`.
2. Read `CONTRIBUTING.md`.
3. Check whether `tasks/current-feature.md` exists. If it does, read it and keep it concise and up to date during longer tasks. If only a legacy `CURRENT_TASK.md` exists, reconcile it into the task ledger before continuing. If no ledger exists, continue without creating one unless the task grows into a long-running shared effort.
4. Read [references/repository.md](references/repository.md) for the repository map and conventions summarized for this skill.
5. Inspect the impacted paths before editing. Prefer `rg`, `find`, and focused file reads over assumptions.

## Own This Scope

Handle changes such as:

- Rename packages, modules, files, directories, docs pages, resources, or skills.
- Reorganize repository structure while keeping imports, docs, tests, and configuration consistent.
- Update `pyproject.toml`, `.github/workflows/`, `mkdocs.yml`, pre-commit configuration, helper scripts, or app entry points.
- Create or maintain repo-local skills under `.agents/skills/`.
- Align `CHANGELOG.md`, documentation, and contributor guidance with repo-wide edits.

Do not use this skill to:

- Redesign algorithms, model behavior, or class responsibilities.
- Change internal logic except for mechanical updates required by a rename, move, or configuration change.
- Introduce new dependencies.
- Perform broad refactors for style only.

## Preserve These Invariants

- Preserve public behavior unless the user explicitly asks for a behavior change.
- Prefer minimal, mechanical edits over clever rewrites.
- Reuse existing repository patterns and naming conventions.
- Keep type hints and Google-style docstrings valid in any touched Python files.
- Avoid reverting unrelated user changes in a dirty worktree.

## Run The Change

1. Map the blast radius.
   Search for imports, docs links, workflow references, package discovery rules, and tests that depend on the target names or paths.
2. Define the non-negotiables.
   Confirm that the work is structural, not a logic redesign, and note the behavior that must stay unchanged.
3. Apply the smallest coordinated edit set.
   Update paths, names, imports, docs, config, changelog, and skill metadata together.
4. Propagate consistency across the repo.
   Check `src/`, `tests/`, `docs/`, `devs/`, `apps/`, `resources/`, and repo-root config files when relevant.
5. Validate.
   Run focused checks that match the change: tests, linters, validators, or targeted import checks.

## Use Repo Conventions

- Treat `src/` as the source of truth for library layout.
- Keep submodule names in gerund form when creating or renaming packages.
- Keep the usual one-class-per-file pattern unless the existing structure clearly differs.
- Mirror library structure under `tests/` when adding or moving tests.
- Keep public docs in `docs/` and internal design material in `devs/`.
- Update `CHANGELOG.md` for user-visible repository changes.

## Structural Change Checklist

- Update imports and package paths.
- Update documentation links and navigation when paths move.
- Update test paths or test module names.
- Update configuration references in `pyproject.toml`, `mkdocs.yml`, and workflow files.
- Update app or resource references if moved content is consumed outside `src/`.
- Update skill references and local metadata if `.agents/skills/` is involved.

## When To Pause And Escalate

Pause and confirm with the user before proceeding if the structural change would:

- Break public APIs or change expected behavior.
- Require deleting or replacing large sections of the repository.
- Conflict with existing uncommitted edits in the same files.
- Depend on a naming choice with non-obvious consequences across the package.
