# Repository map

This map classifies the repository's meaningful files as authored source,
external input, derived data, generated output, configuration, or local
environment state. Update it whenever a file or folder is added, removed,
renamed, or changes responsibility.

## Root layout

```text
aromastatistics/
├── AGENTS.md
├── README.md
├── TODO.md
├── docs/
│   ├── DEVELOPMENT.md
│   └── REPOSITORY_MAP.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── main.py
├── expore.ipynb
├── Multi-Labelled_Smiles_Odors_dataset.parquet
├── fragrance_dataset.parquet
├── src/odor_prediction/
├── tests/
└── artifacts/
```

Local `.git/`, `.venv/`, `.pytest_cache/`, `.cursor/`, and `__pycache__/`
directories are not project source and are intentionally omitted from the
expanded tree.

## Root files

### `README.md`

The user-facing entry point. It states project scope and maturity, provides the
supported quick start and prediction example, summarizes benchmarks and
outputs, links the detailed docs, and records data provenance and scientific
limitations.

Update it when supported capabilities, default commands, headline results,
artifact names, data sources, or major limitations change.

### `TODO.md`

The authored project backlog. It records future work separately from supported
behavior, currently focusing on material-catalog provenance and coverage,
data-driven accord evidence, transparent scoring channels, and validation.

### `AGENTS.md`

Repository-wide maintenance instructions for coding agents and contributors.
It defines source-of-truth documents, required documentation updates,
scientific/data invariants, generated-file handling, and verification rules.

### `docs/DEVELOPMENT.md`

The detailed operational and architectural guide. It explains environment
setup, both data domains, the full single-molecule lifecycle, the experimental
mixture design and gaps, tests, and extension procedures.

### `docs/REPOSITORY_MAP.md`

This file. It records the purpose and ownership of meaningful files and
directories, including generated and untracked development outputs.

### `pyproject.toml`

Authored package configuration:

- project name, version, description, README, and Python requirement;
- direct runtime/development dependencies;
- the `odor-predict` console script;
- Hatchling build backend;
- the `src/odor_prediction` wheel package.

All current dependencies are in the main dependency list. There are no
optional or development groups.

### `uv.lock`

Machine-generated dependency resolution, including exact package versions,
sources, hashes, and the editable local project. Change dependencies with
`uv add`, `uv remove`, or another appropriate `uv` command; do not hand-edit
this file.

### `.python-version`

Pins local tooling to Python 3.14. `pyproject.toml` independently requires
Python 3.14 or newer.

### `.gitignore`

Ignores Python bytecode/build products, `.venv`, pytest cache, and Cursor-local
state. It does not currently ignore datasets or `artifacts/`; generated model
outputs are intentionally present in version control.

### `main.py`

A thin alternate launcher that imports and executes
`odor_prediction.cli.main`. The documented interface is the installed
`odor-predict` console command, but `uv run python main.py ...` reaches the same
parser.

### `expore.ipynb`

An exploratory and data-conversion notebook with large stored DataFrame
outputs. It:

1. loads the molecular parquet;
2. applies the shared `smiles_to_graph()` function;
3. reads an external, semicolon-delimited Latin-1 `fra_cleaned.csv`;
4. displays the fragrance frame;
5. writes `fragrance_dataset.parquet`.

`fra_cleaned.csv` is not in the repository, so the conversion is not
reproducible from a clean checkout. The notebook does not run the supported
training CLI, note alignment, or mixture model. Production logic belongs in
`src/odor_prediction`, not solely in this notebook. The filename's `expore`
spelling is historical and should not be silently renamed because external
references may exist.

## Data files

### `Multi-Labelled_Smiles_Odors_dataset.parquet`

Tracked, externally sourced primary molecular input. It has 4,983 molecules,
`nonStereoSMILES`, `descriptors`, and 138 binary odor columns.

The `descriptors` text column duplicates active label names and is a leakage
source, not an input feature. The source is the Kaggle dataset linked from the
README.

### `fragrance_dataset.parquet`

Tracked imported/derived fragrance data with 24,063 records and 18 columns.
Relevant fields include perfume metadata, `Top`, `Middle`, `Base`,
perfumers, the `Gender` market label, and `mainaccord1` through
`mainaccord5`.

It is attributed to the Fragrantica Kaggle dataset in the README and was
written by `expore.ipynb` from an absent source CSV. It is input to the
experimental formulation code, not the supported molecular CLI.

## Python package: `src/odor_prediction/`

### `__init__.py`

Defines the package docstring and `0.1.0` version. Its deliberately small public
surface exports `MoleculeDataset` and `load_dataset`.

### `cli.py`

Defines the `odor-predict` argparse interface and command dispatch:

- `audit`: validate and summarize molecular data;
- `split`: create fixed leakage-resistant assignments;
- `train`: fit and evaluate prevalence, k-NN, logistic, MLP, or GNN models;
- `predict`: load a trusted joblib artifact and score new SMILES;
- `mixture-train` and `mixture-predict`: train and query experimental accord
  models;
- `inverse-train`: train the experimental accord-to-note proposal model;
- `mixture-recipe`: search note pyramids for weighted target accords, with
  optional weighted `--exclude-accords` constraints and market-gender
  conditioning;
- `material-palette`: search a concrete, versioned material catalog and report
  chemistry-score add/remove/substitution comparisons, optionally conditioned
  on Fragrantica market gender.

This is the source of truth for supported command names, options, defaults, and
paths.

### `data.py`

Owns the molecular data contract:

- constants for SMILES, leakage, and non-target columns;
- immutable `MoleculeDataset`;
- parquet loading and validation;
- canonical/fragment/charge/tautomer identity keys;
- dataset audit and identity-collision summaries.

### `chem.py`

Owns shared chemistry and split logic:

- RDKit molecule parsing;
- radius-2, 2,048-bit Morgan fingerprints and matrices;
- ten global RDKit descriptors;
- transitive standardized-identity grouping;
- greedy leader chemical clustering;
- grouped 70/15/15 assignment;
- both split strategies;
- maximum query-to-training Tanimoto similarity.

### `baselines.py`

Contains sklearn-like model implementations:

- `PrevalenceModel`;
- `TanimotoKNNModel`;
- `FingerprintLogisticModel`;
- `FingerprintDescriptorMLP`;
- `ModelArtifact` joblib persistence.

Despite the module name, the MLP is also located here.

### `graph.py`

Contains graph features and the learned graph model:

- categorical atom and bond feature extraction;
- SMILES-to-PyG conversion, including zero-bond molecules;
- categorical feature encoders;
- residual, edge-aware `OdorGINE`;
- pooled pre-head `encode()` embeddings for transfer;
- sklearn-like `GINEModel` training and prediction.

The exposed molecule embedding is reused by the experimental mixture model.

### `metrics.py`

Contains:

- validation-set per-label F1 threshold tuning;
- top-k precision and recall;
- expected calibration error;
- aggregate and per-label multilabel evaluation;
- whole-chemical-cluster bootstrap intervals.

### `training.py`

Orchestrates supported training and inference:

- model selection;
- split-file loading and alignment checks;
- train/validation/test handling;
- threshold tuning;
- held-out evaluation and similarity breakdown;
- artifact, metric, and prediction-table writing;
- ranked SMILES prediction with applicability labels.

### `formulation.py`

Experimental authored source that bridges the two datasets indirectly:

```text
free-text fragrance note -> odor label(s) -> candidate molecular rows
```

It contains note normalization, a large curated `CROSS_REFERENCE`, exact and
fuzzy matching, candidate SMILES expansion, perfume bag creation,
note-alignment diagnostics, accord vocabulary/target construction, and parquet
loading.

A mapped molecule is a weakly supervised candidate, not a verified ingredient.
Candidate subsampling is deterministic but uniformly samples the candidate
union; the remaining docstring mismatch is described in `DEVELOPMENT.md`.

### `gender.py`

Experimental Fragrantica market-gender evidence shared by recipe and material
palette search. It fits smoothed presence-only Naive Bayes associations from
note/position features, reports `men`/`women`/`unisex` probabilities, and
provides the documented conditioned-ranking blend. These labels describe
corpus marketing categories, not intrinsic smell properties.

### `mixture.py`

Experimental authored source that defines:

- a Deep Sets mean/max baseline;
- learned-query multihead attention pooling;
- `MixtureAccordModel`, which reuses `OdorGINE.encode()`, adds optional
  top/middle/base embeddings, pools candidate molecules, and emits accord
  logits;
- `collate_perfume_bags()`, which deduplicates and flattens perfume bags into a
  PyG batch.

Training, persistence, and CLI orchestration live in the adjacent experimental
mixture modules rather than in this architecture module.

### `recipe_search.py`

Experimental inverse recipe search. It proposes top/middle/base note pyramids,
scores them with the forward mixture model and note-trigger evidence, promotes
diverse alternatives, retrieves matching fragrance references, and supports
weighted target and excluded accords. Exclusions are ranking penalties based
on predicted accord probability, not physical formulation guarantees.

### `material_catalog.py`

Defines and validates the concrete-material catalog contract. It rejects
generic descriptors, unsupported kinds/roles/positions, dosage fields, broken
substitution references, fuzzy or unmapped model proxies, and accord metadata
outside the loaded forward model's vocabulary.

### `material_palette.py`

Experimental concrete-material palette search. It caches forward-model
embeddings for catalog proxies, ranks weighted target and excluded accords
using raw chemistry probabilities, and reports curated metadata alongside
presence/absence removal, addition, and substitution comparisons. It does not
generate amounts or make safety, regulatory, or verified-formula claims.

### `catalogs/perfumery_materials.v1.json`

Versioned authored catalog of concrete naturals and aroma chemicals. Entries
contain stable IDs, model-note proxies, allowed positions, curated roles,
expected accord effects, trade-offs, substitutions, and provenance. It is
source data for `material-palette`, not a generated artifact.

## Tests: `tests/`

### `test_pipeline.py`

Its focused tests cover:

- leakage-column exclusion and audit consistency;
- standardized-form identity grouping;
- no group leakage across partitions;
- graph tensor shapes for a molecule with no bonds;
- prevalence and metric smoke behavior.

### `test_recipe_search.py`

Checks parsing of `--exclude-accords` and verifies that higher excluded-accord
probability lowers the constrained recipe objective. It also checks gender
parsing and gender-filtered reference retrieval.

### `test_gender.py`

Checks note-position evidence, sparse-note fallback, strict label
normalization, and the separation between the accord objective and optional
gender-conditioned ranking.

### `test_material_catalog.py`

Checks catalog schema, concrete-only and no-dosage invariants, substitution
references, and support from the current note mapper and mixture vocabulary.

### `test_material_palette.py`

Checks CLI parsing, chemistry-only target/exclusion scoring, deterministic
catalog-only search, gender classification/conditioning, and exact add/remove
comparison arithmetic with a fake scorer.

Tests do not yet cover full CLI execution, persisted artifacts, formulation
alignment, or automated artifact-backed palette and mixture recipe search.

## Generated outputs: `artifacts/`

Artifacts record results of specific data, code, options, random seeds, and
dependency versions. Regenerate them through code; do not edit their contents
manually.

### `audit.json`

Generated molecular audit containing row/target counts, label support and
cardinality, descriptor consistency, chemistry warnings, identity collisions,
and explicit assumptions.

### `splits.parquet`

Generated row-aligned assignments with canonical SMILES, identity groups,
chemical clusters, and cluster/interpolation partitions.

### `splits.summary.json`

Generated partition counts. Current cluster counts are 3,488 train, 748
validation, and 747 test; interpolation counts are 3,488, 747, and 748.

### Model run directories

The following tracked experiment directories exist:

- `prevalence-cluster_split/`
- `knn-cluster_split/`
- `logistic-cluster_split/`
- `logistic-interpolation_split/`
- `mlp-cluster_split/`
- `gnn-cluster_split/`

Each contains:

- `model.joblib`: executable serialized model artifact;
- `metrics.json`: generated evaluation report;
- `test_predictions.parquet`: generated held-out row-level output.

Directory names encode model and split but not every option. Inspect
`metrics.json` and the creating code before assuming seed, epoch count, class
weighting, or code revision.

### `note_alignment.csv` and `note_alignment.parquet`

Tracked generated forms of the same 1,671-row experimental diagnostic table.
Columns describe note frequency, normalization, matched labels, label count,
match method, fuzzy score, and candidate molecule count. There is no checked-in
command that reproduces these files yet.

## Local and generated internals

- `.git/`: Git object database and repository metadata.
- `.venv/`: uv-managed Python environment and installed packages.
- `.pytest_cache/`: pytest's local execution cache.
- `.cursor/`: local agent/editor state and imported skills.
- `__pycache__/` and `*.pyc`: Python bytecode caches.
- `build/`, `dist/`, `wheels/`, `*.egg-info`: package build outputs if created.

None of these are authored application source. Do not document files inside
them individually, commit them, or use installed `.venv` copies as the source
of truth for package code.
