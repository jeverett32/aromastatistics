from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from odor_prediction.baselines import (
    FingerprintDescriptorMLP,
    FingerprintLogisticModel,
    ModelArtifact,
    PrevalenceModel,
    TanimotoKNNModel,
)
from odor_prediction.chem import maximum_train_similarity
from odor_prediction.data import MoleculeDataset
from odor_prediction.metrics import (
    cluster_bootstrap_interval,
    evaluate_multilabel,
    tune_thresholds,
)


def save_json(value: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def read_splits(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _make_model(
    model_name: str,
    epochs: int,
    seed: int,
    positive_weighting: bool,
):
    if model_name == "prevalence":
        return PrevalenceModel()
    if model_name == "knn":
        return TanimotoKNNModel()
    if model_name == "logistic":
        return FingerprintLogisticModel(
            class_weight="balanced" if positive_weighting else None
        )
    if model_name == "mlp":
        return FingerprintDescriptorMLP(
            epochs=epochs, seed=seed, positive_weighting=positive_weighting
        )
    if model_name == "gnn":
        from odor_prediction.graph import GINEModel

        return GINEModel(
            epochs=epochs, seed=seed, positive_weighting=positive_weighting
        )
    raise ValueError(f"Unknown model: {model_name}")


def _macro_auprc(targets: np.ndarray, probabilities: np.ndarray) -> float:
    values = []
    for column in range(targets.shape[1]):
        if 0 < targets[:, column].sum() < len(targets):
            values.append(
                average_precision_score(targets[:, column], probabilities[:, column])
            )
    return float(np.mean(values)) if values else float("nan")


def _similarity_breakdown(
    targets: np.ndarray, probabilities: np.ndarray, similarities: np.ndarray
) -> list[dict[str, float | int | str]]:
    results = []
    boundaries = (0.0, 0.3, 0.5, 0.7, 0.85, 1.01)
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        mask = (similarities >= lower) & (similarities < upper)
        if not mask.any():
            continue
        results.append(
            {
                "range": f"[{lower:.2f}, {min(upper, 1.0):.2f})",
                "molecules": int(mask.sum()),
                "macro_auprc": _macro_auprc(targets[mask], probabilities[mask]),
                "micro_auprc": float(
                    average_precision_score(targets[mask].ravel(), probabilities[mask].ravel())
                ),
            }
        )
    return results


def train_and_evaluate(
    dataset: MoleculeDataset,
    split_assignments: pd.DataFrame,
    output_directory: str | Path,
    model_name: str = "logistic",
    split_column: str = "cluster_split",
    epochs: int = 80,
    seed: int = 42,
    positive_weighting: bool = False,
    bootstrap_iterations: int = 200,
) -> dict:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    if split_column not in split_assignments:
        raise ValueError(f"Split column {split_column!r} is not present")
    if len(split_assignments) != len(dataset.frame):
        raise ValueError("Split assignments and dataset have different row counts")
    if not np.array_equal(
        split_assignments["row_id"].to_numpy(), dataset.frame["row_id"].to_numpy()
    ):
        raise ValueError("Split row IDs do not align with the dataset")

    splits = split_assignments[split_column].to_numpy()
    masks = {name: splits == name for name in ("train", "validation", "test")}
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("Train, validation, and test partitions must all be non-empty")

    smiles = np.asarray(dataset.smiles, dtype=object)
    targets = dataset.targets
    model = _make_model(model_name, epochs, seed, positive_weighting)
    fit_kwargs = {}
    if model_name in {"mlp", "gnn"}:
        fit_kwargs = {
            "validation_smiles": smiles[masks["validation"]].tolist(),
            "validation_targets": targets[masks["validation"]],
        }
    model.fit(
        smiles[masks["train"]].tolist(),
        targets[masks["train"]],
        **fit_kwargs,
    )

    validation_probabilities = model.predict_proba(
        smiles[masks["validation"]].tolist()
    )
    thresholds = tune_thresholds(
        targets[masks["validation"]], validation_probabilities
    )
    test_smiles = smiles[masks["test"]].tolist()
    test_targets = targets[masks["test"]]
    test_probabilities = model.predict_proba(test_smiles)
    similarities = maximum_train_similarity(
        test_smiles, smiles[masks["train"]].tolist()
    )

    metrics = evaluate_multilabel(
        test_targets, test_probabilities, dataset.target_names, thresholds
    )
    metrics.update(
        {
            "model": model_name,
            "split": split_column,
            "positive_weighting": positive_weighting,
            "partition_sizes": {
                name: int(mask.sum()) for name, mask in masks.items()
            },
            "similarity_breakdown": _similarity_breakdown(
                test_targets, test_probabilities, similarities
            ),
        }
    )
    if bootstrap_iterations > 0:
        test_groups = split_assignments.loc[
            masks["test"], "chemical_cluster"
        ].to_numpy()
        metrics["macro_auprc_cluster_bootstrap_95ci"] = cluster_bootstrap_interval(
            test_targets,
            test_probabilities,
            test_groups,
            _macro_auprc,
            iterations=bootstrap_iterations,
            seed=seed,
        )

    artifact = ModelArtifact(
        model_name=model_name,
        target_names=dataset.target_names,
        model=model,
        thresholds=thresholds,
        training_smiles=tuple(smiles[masks["train"]].tolist()),
    )
    artifact.save(output_directory / "model.joblib")
    save_json(metrics, output_directory / "metrics.json")

    prediction_columns = {
        "row_id": dataset.frame.loc[masks["test"], "row_id"].to_numpy(),
        "smiles": test_smiles,
        "chemical_cluster": split_assignments.loc[
            masks["test"], "chemical_cluster"
        ].to_numpy(),
        "max_train_tanimoto": similarities,
    }
    for column, name in enumerate(dataset.target_names):
        prediction_columns[f"true__{name}"] = test_targets[:, column].astype(np.int8)
        prediction_columns[f"probability__{name}"] = test_probabilities[:, column]
        prediction_columns[f"prediction__{name}"] = (
            test_probabilities[:, column] >= thresholds[column]
        ).astype(np.int8)
    predictions = pd.DataFrame(prediction_columns)
    predictions.to_parquet(output_directory / "test_predictions.parquet", index=False)
    return metrics


def predict_smiles(
    artifact: ModelArtifact, smiles: list[str], top_k: int = 10
) -> list[dict[str, Any]]:
    probabilities = artifact.model.predict_proba(smiles)
    training_smiles = getattr(artifact, "training_smiles", ())
    similarities = (
        maximum_train_similarity(smiles, list(training_smiles))
        if training_smiles
        else np.full(len(smiles), np.nan)
    )
    output = []
    for row, value in enumerate(smiles):
        order = np.argsort(probabilities[row])[::-1][:top_k]
        predictions = [
            {
                "label": artifact.target_names[index],
                "probability": float(probabilities[row, index]),
                "above_threshold": bool(
                    artifact.thresholds is None
                    or probabilities[row, index] >= artifact.thresholds[index]
                ),
            }
            for index in order
        ]
        similarity = float(similarities[row])
        if np.isnan(similarity):
            applicability = "unknown"
        elif similarity < 0.3:
            applicability = "out_of_domain"
        elif similarity < 0.5:
            applicability = "low_similarity"
        else:
            applicability = "within_domain"
        output.append(
            {
                "smiles": value,
                "max_train_tanimoto": None if np.isnan(similarity) else similarity,
                "applicability": applicability,
                "predictions": predictions,
            }
        )
    return output
