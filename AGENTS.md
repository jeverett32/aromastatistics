# Agent instructions

These instructions apply to the entire repository.

## Start with the project record

Before changing code, data, commands, or structure, read:

1. `README.md` for supported scope and user-facing behavior.
2. `docs/DEVELOPMENT.md` for data contracts and workflows.
3. `docs/REPOSITORY_MAP.md` for file ownership and maturity.

Inspect the working tree and preserve existing user changes. Experimental,
untracked fragrance work may be intentional.

## Keep documentation synchronized

Documentation is part of every relevant change, not deferred cleanup:

- Update `docs/REPOSITORY_MAP.md` when files/folders are added, removed,
  renamed, generated, tracked, or given a new responsibility.
- Update `docs/DEVELOPMENT.md` when setup, dependencies, schemas, commands,
  defaults, models, data flow, metrics, artifacts, tests, or known gaps change.
- Update `README.md` when supported scope, quick-start commands, headline
  results, outputs, provenance, or user-visible limitations change.
- Update this file when agent maintenance rules or project invariants change.
- If no documentation change is needed, verify that the existing description
  remains true before finishing.

Never describe planned or partial behavior as supported. Clearly separate the
CLI-backed single-molecule pipeline from experimental formulation/mixture code.

## Preserve project invariants

- Use `uv` for dependencies and commands; use `uv add`/`uv remove` instead of
  hand-editing `uv.lock`.
- Never use molecular `descriptors` as a feature; it serializes target labels.
- Keep canonical, fragment-parent, charge-parent, and tautomer-related records
  grouped so identities do not leak across splits.
- Fit on train, tune thresholds/early stopping on validation, and evaluate test
  only as held-out data.
- Keep target ordering aligned across datasets, artifacts, metrics, and
  prediction columns.
- Do not treat fragrance-note candidate molecules as verified ingredients or
  the fragrance parquet as molecular ground truth.
- Put reusable logic in `src/odor_prediction` with tests. Notebooks are
  exploration clients, not the sole source of production logic.

## Generated files and verification

Regenerate artifacts through code; do not manually edit model joblibs,
parquets, metric reports, audit/split outputs, notebook output, or lockfiles.
Do not load untrusted joblib artifacts.

Run the narrowest relevant tests while developing and `uv run pytest` before
handoff for code changes. Add tests when behavior changes, especially for data
leakage, split integrity, persistence, formulation, or mixture logic. Report
any test not run and its reason.
