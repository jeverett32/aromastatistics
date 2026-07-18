# Single-molecule odor prediction

This project predicts 138 odor labels from one molecule's SMILES string. It does
not predict the smell of mixtures or the products of chemical reactions: the
dataset contains neither mixture composition nor reaction records.

The parquet contains 4,983 molecules. Labels are sparse and imbalanced, and the
`descriptors` text column is a direct serialization of the labels. The pipeline
therefore excludes that column and evaluates primarily on chemically clustered,
held-out molecules.

## Setup and first benchmark

```bash
uv sync
uv run odor-predict audit
uv run odor-predict split
uv run odor-predict train --model prevalence
uv run odor-predict train --model knn
uv run odor-predict train --model logistic
```

The default training split is `cluster_split`, the realistic novel-chemistry
test. `interpolation_split` is available as an easier in-distribution upper
bound:

```bash
uv run odor-predict train --model logistic \
  --split-column interpolation_split
```

Train the learned-feature models only after comparing the simple baselines:

```bash
uv run odor-predict train --model mlp --epochs 80
uv run odor-predict train --model gnn --epochs 80
```

The GNN is a compact, residual GINE network with categorical atom/bond
embeddings, edge-aware message passing, sum/mean/max pooling, and normalized
RDKit molecular descriptors. Try `--positive-weighting` as a separate
rare-label recall experiment; it can worsen probability calibration.

### Initial cluster-held-out results

| Model | Macro AUPRC | Micro AUPRC | Sample F1 |
|---|---:|---:|---:|
| Label prevalence | 0.036 | 0.177 | 0.193 |
| Tanimoto 10-NN | 0.255 | 0.367 | 0.348 |
| ECFP logistic | **0.279** | 0.395 | **0.366** |
| ECFP + descriptors MLP (40 epochs) | 0.263 | **0.428** | 0.358 |
| GINE + descriptors (10 CPU epochs) | 0.219 | 0.377 | 0.341 |

These are first-pass benchmark results, not final model claims. Logistic
regression is the current default because it has the strongest macro AUPRC and
is inexpensive to retrain. The GNN needs tuning and repeated-seed evaluation
before drawing conclusions about learned graph features.

## Predict a new molecule

```bash
uv run odor-predict predict \
  --artifact artifacts/logistic-cluster_split/model.joblib \
  --smiles "CCO" "CC(=O)OC1=CC=CC=C1C(=O)O" \
  --top-k 10
```

Treat output probabilities as model scores within the training applicability
domain. The saved test predictions include each molecule's maximum Tanimoto
similarity to training data.

## Outputs

- `artifacts/audit.json`: target support, chemistry warnings, and identity collisions
- `artifacts/splits.parquet`: fixed identity groups, chemical clusters, and partitions
- `artifacts/<model>-<split>/model.joblib`: reusable model and validation thresholds
- `artifacts/<model>-<split>/metrics.json`: aggregate and per-label metrics
- `artifacts/<model>-<split>/test_predictions.parquet`: labels, scores, and applicability

Primary model selection uses macro AUPRC. Reports also include micro AUPRC,
sample F1/Jaccard, precision/recall at 3 and 5, ROC-AUC, Brier score, NLL,
calibration error, per-label support, similarity-stratified results, and a
chemical-cluster bootstrap interval.

## Important limitations

- Zeros are assumed to be negative labels, although the source may mean
  “unreported.” This assumption must be revisited if provenance is recovered.
- SMILES have no stereochemistry; enantiomer-specific odor cannot be learned.
- Concentration, volatility, temperature, medium, and human-panel metadata are
  absent.
- Salts, charged forms, tautomers, disconnected structures, and unusual
  inorganic records exist. Standardized identity collisions are kept within a
  single split to prevent leakage.
- Predictions are odor-database annotation predictions, not controlled sensory
  measurements.

Run tests with:

```bash
uv run pytest
```
Multi-Labelled_Smiles_Odors_dataset got from https://www.kaggle.com/datasets/aryanamitbarsainyan/multi-labelled-smiles-odors-dataset

Our first model will just predict scent labels for a new single molecule