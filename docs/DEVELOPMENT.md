# Development workflow

This guide describes how the repository currently works. Run commands from the
repository root unless a command says otherwise.

## 1. Environment

The project requires Python 3.14 or newer and uses `uv` for environment,
dependency, command, and lockfile management.

```bash
uv sync
```

`uv sync` reads `pyproject.toml` and `uv.lock`, creates or updates `.venv`, and
installs the package in editable form. The package's console entry point is:

```text
odor-predict = odor_prediction.cli:main
```

Direct dependencies currently include pandas, PyArrow, RDKit, scikit-learn,
PyTorch, PyTorch Geometric, RapidFuzz, pytest, and ipykernel. There are no
separate development dependency groups, formatter, linter, static type checker,
pre-commit hooks, CI workflow, container, task runner, or release procedure.
Do not document such a command as supported until its configuration is added.

The repository installs `ipykernel`, but not Jupyter Notebook or JupyterLab.
Notebook launch therefore depends on the surrounding development environment.

## 2. The two data domains

### Molecular odor data

`Multi-Labelled_Smiles_Odors_dataset.parquet` is the supported pipeline's
primary input. It contains 4,983 rows and:

- `nonStereoSMILES`: the molecular representation;
- `descriptors`: a semicolon-separated serialization of the target labels;
- 138 binary odor-label columns.

`load_dataset()` inserts a stable, zero-based `row_id` after loading. It rejects
missing required columns, null SMILES or targets, non-binary target values, an
empty target set, and SMILES that RDKit cannot parse.

The `descriptors` column must never be used as a model feature because it
directly reveals the targets. `row_id`, `nonStereoSMILES`, and `descriptors` are
the only non-target columns recognized by the molecular loader.

### Fragrance data

`fragrance_dataset.parquet` contains 24,063 perfume records, including
free-text `Top`, `Middle`, and `Base` notes and `mainaccord1` through
`mainaccord5`. Its `Gender` marketing label contains 11,376 `women`, 7,698
`unisex`, and 4,989 `men` records. It is a separate semantic domain: it does
not provide molecule identifiers, measured ingredient quantities, or actual
formulations.

`expore.ipynb` created this parquet from `fra_cleaned.csv`, but that CSV is not
present in the repository. Consequently the conversion is not reproducible
from a fresh checkout. Code must not join a fragrance note directly to a
specific SMILES as if a verified ingredient relationship existed.

## 3. Supported single-molecule pipeline

The canonical flow is:

```mermaid
flowchart LR
    sourceData[Molecular parquet] --> audit[Audit]
    sourceData --> split[Identity grouping and splits]
    split --> train[Fit model on train]
    train --> validate[Tune thresholds on validation]
    validate --> evaluate[Evaluate once on test]
    evaluate --> artifacts[Model metrics and predictions]
    artifacts --> predict[Predict new SMILES]
```

### Stage A: audit

```bash
uv run odor-predict audit
```

Custom paths are supported:

```bash
uv run odor-predict audit \
  --data INPUT.parquet \
  --output OUTPUT.json
```

The command loads and validates the molecular data, then writes label support,
label cardinality, descriptor/target consistency, chemistry warnings, modeling
assumptions, and standardized-identity collision counts. The default output is
`artifacts/audit.json`.

Identity checks use four non-stereochemical forms: canonical SMILES, fragment
parent, charge parent, and tautomer parent. Current audit values are generated
facts, not hard-coded contracts; regenerate the audit after replacing or
cleaning the dataset.

### Stage B: create fixed splits

```bash
uv run odor-predict split
```

Options:

```bash
uv run odor-predict split \
  --data INPUT.parquet \
  --output artifacts/splits.parquet \
  --seed 42 \
  --similarity-threshold 0.60
```

The split process:

1. Computes radius-2, 2,048-bit Morgan fingerprints.
2. Uses union-find to keep records sharing any standardized identity in one
   `identity_group`.
3. Greedily groups identity groups into `chemical_cluster` values using
   representative-fingerprint Tanimoto similarity.
4. Assigns whole groups to 70/15/15 train, validation, and test partitions
   while approximately balancing row count and aggregate label support.
5. Writes both `cluster_split` and `interpolation_split`.

`cluster_split` groups whole chemical clusters and is the primary,
novel-chemistry evaluation. `interpolation_split` groups identities only and is
an easier in-distribution comparison. Neither split may place one identity
group across partitions.

The output parquet has `row_id`, `canonical_smiles`, `identity_group`,
`chemical_cluster`, `cluster_split`, and `interpolation_split`. A sibling
`splits.summary.json` records partition sizes. Split rows are positionally
coupled to the loaded dataset; training verifies both row count and `row_id`.

### Stage C: train models

Run inexpensive baselines first:

```bash
uv run odor-predict train --model prevalence
uv run odor-predict train --model knn
uv run odor-predict train --model logistic
```

Then compare learned-feature models when compute permits:

```bash
uv run odor-predict train --model mlp --epochs 80
uv run odor-predict train --model gnn --epochs 80
```

Useful options:

```bash
uv run odor-predict train \
  --data Multi-Labelled_Smiles_Odors_dataset.parquet \
  --splits artifacts/splits.parquet \
  --model logistic \
  --split-column cluster_split \
  --output-dir artifacts/my-run \
  --seed 42 \
  --bootstrap-iterations 200
```

`--positive-weighting` changes class weighting for logistic regression and
positive BCE weighting for MLP/GNN models. It is an experiment, not a default.
`--epochs` only affects MLP and GNN.

All model families expose `fit(smiles, targets)` and
`predict_proba(smiles)` behavior:

- `prevalence`: repeats training-set label prevalence;
- `knn`: similarity-weighted labels from up to ten Morgan/Tanimoto neighbors;
- `logistic`: one-vs-rest logistic regression over Morgan bits;
- `mlp`: Morgan bits plus ten standardized RDKit global descriptors;
- `gnn`: residual GINE message passing over categorical atoms and bonds, with
  sum/mean/max pooling and the same standardized global descriptors.

Training fits only the train partition. MLP and GNN use validation data for
early stopping. Every model tunes one F1 threshold per sufficiently supported
label on validation data, then evaluates once on test data. Do not tune model
choices or thresholds against test output.

### Stage D: evaluate and persist

The default output directory is:

```text
artifacts/<model>-<split-column>/
```

Each run writes:

- `model.joblib`: a `ModelArtifact` containing the fitted model, ordered target
  names, validation thresholds, and training SMILES;
- `metrics.json`: aggregate and per-label metrics, partition sizes,
  similarity-stratified results, and optional cluster bootstrap interval;
- `test_predictions.parquet`: test `row_id`, SMILES, chemical cluster,
  maximum train Tanimoto similarity, and `true__`, `probability__`, and
  `prediction__` columns for every label.

Primary comparison uses macro AUPRC. The report also calculates micro AUPRC,
macro/micro ROC-AUC, sample F1 and Jaccard, precision/recall at 3 and 5, mean
Brier score, binary NLL, expected calibration error, and supported-label count.
The 95% interval resamples whole chemical clusters rather than individual rows.

### Stage E: predict

```bash
uv run odor-predict predict \
  --artifact artifacts/logistic-cluster_split/model.joblib \
  --smiles "CCO" "CC(=O)OC1=CC=CC=C1C(=O)O" \
  --top-k 10
```

The JSON result includes top labels, probabilities, threshold status, and
maximum similarity to the artifact's training molecules. Applicability is:

- below `0.30`: `out_of_domain`;
- `0.30` to below `0.50`: `low_similarity`;
- `0.50` or above: `within_domain`;
- unavailable training fingerprints: `unknown`.

Invalid SMILES fail during RDKit featurization. A joblib artifact is executable
Python serialization: only load artifacts from trusted sources, and use an
environment compatible with the versions that created them.

## 4. Experimental fragrance-mixture path

This path provides experimental training, prediction, inverse-model training,
and recipe-search commands:

```mermaid
flowchart LR
    fragranceNotes[Top middle base notes] --> noteMap[Normalize and map notes]
    odorLabels[138 molecular odor labels] --> noteMap
    molecules[Labeled molecules] --> candidateBags[Candidate molecule bags]
    noteMap --> candidateBags
    candidateBags --> molecularEncoder[Pretrained OdorGINE encoder]
    molecularEncoder --> setPool[Attention or Deep Sets pooling]
    setPool --> accords[Predicted perfume accords]
```

`formulation.py` normalizes a note and resolves it by exact match, curated
cross-reference, or RapidFuzz match. Matched odor labels expand to the union of
all molecular-dataset SMILES carrying those labels. A perfume becomes
`(position, note, smiles)` triples, where position is top, middle, or base.
`accord_vocabulary()` and `accord_targets()` derive supported multilabel targets
from the five main-accord columns.

This is weak supervision. A candidate molecule bag is neither an ingredient
list nor a reconstruction of a formula. Broad labels can produce hundreds of
candidates.

`mixture.py` reuses `OdorGINE.encode()` as a frozen or fine-tuned molecule
encoder, projects each molecule embedding, optionally adds a note-position
embedding, and pools a variable-sized set with attention or a Deep Sets
baseline. Its head emits accord logits. `collate_perfume_bags()` deduplicates a
SMILES within each perfume and flattens a perfume minibatch into a PyG batch.

`mixture-recipe` uses an inverse accord-to-note model to propose top, middle,
and base notes, then re-ranks candidates with the forward mixture model.
`--accords` accepts weighted targets such as `woody:2,floral`.
`--exclude-accords` accepts weighted avoidance constraints such as
`smoky:2,leather`. The constrained score multiplies target satisfaction by the
weighted geometric mean of each excluded accord's predicted absence. Reference
perfumes listing an excluded accord are omitted. This is model-guided ranking,
not a guarantee that an accord is physically or perceptually absent.

Both `mixture-recipe` and `material-palette` accept
`--gender {men,women,unisex}`. `gender.py` fits a presence-only Naive Bayes
evidence model from Fragrantica note-and-position counts, with note-only
backoff for sparse position evidence. Every generated recipe or palette reports
all three estimated probabilities. When a gender is requested, ranking uses a
geometric blend of 75% existing accord objective and 25% requested-gender fit;
recipe references are also filtered to the requested source label. With no
flag, gender does not alter ranking.

These values estimate Fragrantica market classification, not an inherent
physical, olfactory, or personal property. They are derived from the same
fragrance corpus used by the experimental mixture path and therefore provide
an interpretable association channel, not independent external validation.

`material-palette` is a separate, catalog-only workflow for perfumer-facing
experiments:

```bash
uv run odor-predict material-palette \
  --accords "woody:2, fresh" \
  --exclude-accords "sweet, smoky" \
  --palette-size 6 \
  --n-palettes 3
```

The packaged `perfumery_materials.v1.json` catalog records concrete naturals
and aroma chemicals, allowed positions, curated roles, expected effects,
trade-offs, substitutions, and provenance. Validation rejects generic
descriptors, fuzzy or unmapped model proxies, unsupported accord tags, broken
references, and dosage fields. Palette search uses only the forward model's
raw chemistry probabilities for its target/exclusion objective, so literal
accord names and post-hoc name boosts cannot improve that component. Optional
gender conditioning is reported and blended as a separate ranking component.

Each result includes leave-one-out removal comparisons, candidate additions,
and curated substitutions. Deltas mean “comparison minus baseline” unless the
field explicitly says contribution. They measure model sensitivity to proxy
presence, not causal sensory effect. The workflow intentionally has no
amounts, usage ranges, safety data, or regulatory claims.

Known gaps and caveats:

- mixture and inverse-model evaluation remains experimental;
- tests cover exclusion scoring and CLI parsing, but not artifact-backed recipe
  search end to end;
- note-alignment artifact generation has no checked-in command;
- the notebook does not train or invoke the mixture model;
- candidate subsampling is deterministic across processes, but remains uniform
  over the union despite the “stratified” wording in its docstring;
- catalog material proxies still resolve through broad odor-label candidate
  bags rather than verified ingredient structures;
- presence/absence comparisons cannot model concentration, evaporation,
  physical interactions, or natural-material variability;
- attention pooling provides weighted ingredient pooling but no preceding
  ingredient self-attention block.

These gaps must remain documented until code and tests resolve them.

## 5. Tests and verification

Run:

```bash
uv run pytest
```

Current tests check:

- exclusion of descriptor leakage;
- molecular data loading and audit behavior;
- standardized identity grouping;
- grouped split isolation;
- PyG shapes for a molecule with no bonds;
- prevalence-model and metrics smoke behavior;
- excluded-accord scoring and parsing;
- material-catalog schema and model-proxy support;
- deterministic palette scoring and add/remove/substitution arithmetic;
- Fragrantica market-gender evidence, sparse-note fallback, conditioned
  ranking, parser behavior, and gender-filtered references.

There are no automated integration tests for full CLI execution, artifact
round-trips, the full training workflow, formulation alignment, or
artifact-backed palette search. Add focused tests when changing those areas.

For code changes, use this minimum handoff:

1. Run the narrowest relevant tests while iterating.
2. Run `uv run pytest` before completion.
3. If behavior or files changed, update README and/or this guide and the
   repository map in the same change.
4. Report tests that were not run and why.

## 6. How to extend the project

### Add a single-molecule model

1. Implement compatible fit and probability methods in `baselines.py` or a
   focused module.
2. Add the model to `_make_model()` in `training.py`.
3. Add the CLI choice in `cli.py`.
4. Ensure validation data is passed if the model performs early stopping.
5. Add tests for shapes, deterministic setup, and persistence.
6. Document its features, options, artifact compatibility, and benchmark.

### Change the molecular schema

Update `data.py` first. Then regenerate audit and split outputs, retrain models,
and update tests and documentation. Never silently reinterpret a metadata
column as a target or feature. Keep target order stable across training,
metrics, prediction columns, and saved artifacts.

### Change splitting or metrics

Treat split assignments and held-out metrics as experimental protocol. Explain
why the protocol changed, add leakage/invariant tests, regenerate affected
artifacts, and do not compare new scores directly to old scores without
disclosing the change.

### Add a dependency

Use `uv add PACKAGE` so `pyproject.toml` and `uv.lock` remain synchronized.
Use dependency groups if development-only tooling is introduced. Do not
hand-edit `uv.lock`.

### Move notebook logic into production

Extract reusable logic into `src/odor_prediction`, add tests and a reproducible
command, and reduce the notebook to an example or analysis client. Notebook
outputs are not an API or a reliable data build system.
