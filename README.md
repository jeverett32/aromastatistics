# Aroma Statistics

This Python project studies multilabel odor prediction from molecular structure.
Its working, command-line pipeline predicts 138 odor labels for one molecule
from a SMILES string. A second, experimental code path maps free-text perfume
notes to candidate molecules and defines a set-of-graphs model for perfume
accords.

These are different levels of maturity:

- **Supported:** audit molecular data, create leakage-resistant splits, train
  five single-molecule model families, evaluate them, save artifacts, and
  predict labels for new SMILES.
- **Experimental:** train and query perfume-mixture accord models, and search
  for note pyramids or concrete-material palettes that favor requested accords
  while avoiding specified accords. These outputs use weak note-to-molecule
  supervision and are not verified perfume formulations.

The main molecular dataset has 4,983 molecules and 138 sparse, imbalanced
labels. Its `descriptors` column is a text serialization of those labels, so it
is explicitly excluded from model features.

## Documentation

- [Development workflow](docs/DEVELOPMENT.md): setup, data contracts, pipeline
  stages, model behavior, validation, extension points, and current gaps.
- [Repository map](docs/REPOSITORY_MAP.md): purpose and ownership of every
  meaningful folder and file.
- [AGENTS.md](AGENTS.md): repository rules for agents and contributors,
  including when these documents must be updated.

## Quick start

Install [uv](https://docs.astral.sh/uv/), clone the repository, and run these
commands from its root:

```bash
uv sync
uv run odor-predict audit
uv run odor-predict split
uv run odor-predict train --model prevalence
uv run odor-predict train --model knn
uv run odor-predict train --model logistic
uv run pytest
```

Python 3.14 is pinned in `.python-version`. `uv sync` creates `.venv`, installs
the locked dependencies from `uv.lock`, and installs this package so the
`odor-predict` command is available.

The commands above use these defaults:

- input dataset: `Multi-Labelled_Smiles_Odors_dataset.parquet`
- audit report: `artifacts/audit.json`
- split assignments: `artifacts/splits.parquet`
- split strategy: `cluster_split`
- seed: `42`
- training output: `artifacts/<model>-<split>/`

The default `cluster_split` keeps chemical clusters together and measures
generalization to less familiar chemistry. The `interpolation_split` keeps
standardized identities together but is an easier, more in-distribution
comparison:

```bash
uv run odor-predict train --model logistic \
  --split-column interpolation_split
```

After establishing the inexpensive baselines, train learned-feature models:

```bash
uv run odor-predict train --model mlp --epochs 80
uv run odor-predict train --model gnn --epochs 80
```

`--positive-weighting` is an optional rare-label recall experiment for
logistic, MLP, and GNN models. It can reduce probability calibration and should
be evaluated as a separate run.

## Predict a new molecule

```bash
uv run odor-predict predict \
  --artifact artifacts/logistic-cluster_split/model.joblib \
  --smiles "CCO" "CC(=O)OC1=CC=CC=C1C(=O)O" \
  --top-k 10
```

The command emits JSON with ranked labels, model probabilities, validation-set
threshold decisions, maximum Tanimoto similarity to training chemistry, and an
applicability category. Probabilities are model scores within the training
domain, not physical measurements of perceived odor.

## Experimental accord-constrained recipe search

With trained forward and inverse mixture artifacts, request desired accords
and optionally penalize accords that should be absent:

```bash
uv run odor-predict mixture-recipe \
  --accords "woody:2, floral" \
  --exclude-accords "smoky:2, leather" \
  --gender unisex
```

Weights control the relative reward or penalty. Exclusions affect candidate
ranking and filter the displayed reference perfumes; they do not guarantee
physical absence. The output reports each excluded accord's predicted score so
the constraint can be inspected. `--gender` optionally re-ranks candidates and
filters references using note-position associations with Fragrantica's
`men`/`women`/`unisex` marketing labels. Without the flag, every recipe still
reports its estimated market classification and probabilities.

## Experimental concrete-material palette assistant

Unlike the note-pyramid search, `material-palette` only recommends entries from
a strict, versioned catalog of concrete naturals and aroma chemicals:

```bash
uv run odor-predict material-palette \
  --accords "woody:2, fresh" \
  --exclude-accords "sweet, smoky" \
  --gender unisex \
  --palette-size 6
```

The command reports curated roles, expected effects, alternatives to test, raw
chemistry-model scores, and presence/absence comparisons for removing, adding,
or substituting materials. Generic entries such as “woody notes” cannot enter
the palette, and the target/exclusion objective does not use lexical
accord-name boosts. When requested, market-gender fit is a separate,
Fragrantica-derived re-ranking component; every palette reports its estimated
classification even when no gender is requested.

This is a comparative palette assistant, not a formula generator. It provides
no percentages, dosage ranges, safety advice, regulatory checks, or verified
ingredient chemistry. Predicted contributions describe model-score changes
when a proxy material is present or absent; they are not causal sensory
measurements. Gender output describes corpus marketing associations, not an
intrinsic physical or sensory property of a fragrance.

## Current benchmark

These are first-pass, cluster-held-out results, not final model claims:

| Model | Macro AUPRC | Micro AUPRC | Sample F1 |
|---|---:|---:|---:|
| Label prevalence | 0.036 | 0.177 | 0.193 |
| Tanimoto 10-NN | 0.255 | 0.367 | 0.348 |
| ECFP logistic | **0.279** | 0.395 | **0.366** |
| ECFP + descriptors MLP (40 epochs) | 0.263 | **0.428** | 0.358 |
| GINE + descriptors (10 CPU epochs) | 0.219 | 0.377 | 0.341 |

Logistic regression is the current default because it has the strongest macro
AUPRC and is inexpensive to retrain. The learned models need tuning and
repeated-seed evaluation before stronger conclusions are justified.

## Generated outputs

- `artifacts/audit.json`: data support, assumptions, chemistry warnings, and
  identity collisions.
- `artifacts/splits.parquet` and `splits.summary.json`: fixed identity groups,
  chemical clusters, partitions, and counts.
- `artifacts/<model>-<split>/model.joblib`: model, label ordering, validation
  thresholds, and training SMILES.
- `artifacts/<model>-<split>/metrics.json`: aggregate, per-label, calibration,
  applicability, and bootstrap metrics.
- `artifacts/<model>-<split>/test_predictions.parquet`: true labels,
  probabilities, thresholded predictions, and train similarity.
- `artifacts/note_alignment.{csv,parquet}`: experimental diagnostics for
  free-text fragrance-note alignment.

Model selection primarily uses macro AUPRC. Reports also include micro AUPRC,
sample F1/Jaccard, precision/recall at 3 and 5, ROC-AUC, Brier score, binary
NLL, calibration error, per-label support, similarity ranges, and a
chemical-cluster bootstrap interval.

## Data sources and limits

- Molecular odor labels:
  [Multi-Labelled SMILES Odors Dataset](https://www.kaggle.com/datasets/aryanamitbarsainyan/multi-labelled-smiles-odors-dataset)
- Perfume notes and accords:
  [Fragrantica.com Fragrance Dataset](https://www.kaggle.com/datasets/olgagmiufana1/fragrantica-com-fragrance-dataset)

Important limits:

- A zero target is treated as a negative, though it may mean “unreported” in
  the source data.
- Molecular SMILES do not carry stereochemistry, so enantiomer-specific odor
  cannot be learned.
- Concentration, volatility, temperature, medium, and human-panel metadata are
  absent.
- Salts, charges, tautomers, disconnected structures, and unusual inorganic
  records exist. Related standardized identities are grouped into one split.
- Molecular predictions estimate database annotations, not controlled sensory
  measurements.
- The fragrance dataset does not identify ingredient molecules. Experimental
  note alignment creates weakly supervised candidate molecule bags; it does
  not reconstruct real perfume formulations.
