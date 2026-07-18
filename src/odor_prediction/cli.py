from __future__ import annotations

import argparse
import json
from pathlib import Path

from odor_prediction.baselines import ModelArtifact
from odor_prediction.chem import make_splits
from odor_prediction.data import audit_dataset, load_dataset
from odor_prediction.training import (
    predict_smiles,
    read_splits,
    save_json,
    train_and_evaluate,
)

DEFAULT_DATA = Path("Multi-Labelled_Smiles_Odors_dataset.parquet")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and use single-molecule odor-label models."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="Validate and summarize the dataset")
    audit.add_argument("--data", type=Path, default=DEFAULT_DATA)
    audit.add_argument("--output", type=Path, default=Path("artifacts/audit.json"))

    split = subparsers.add_parser(
        "split", help="Create leakage-resistant fixed partitions"
    )
    split.add_argument("--data", type=Path, default=DEFAULT_DATA)
    split.add_argument("--output", type=Path, default=Path("artifacts/splits.parquet"))
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--similarity-threshold", type=float, default=0.60)

    train = subparsers.add_parser("train", help="Train and evaluate one model")
    train.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train.add_argument("--splits", type=Path, default=Path("artifacts/splits.parquet"))
    train.add_argument(
        "--model",
        choices=("prevalence", "knn", "logistic", "mlp", "gnn"),
        default="logistic",
    )
    train.add_argument(
        "--split-column",
        choices=("cluster_split", "interpolation_split"),
        default="cluster_split",
    )
    train.add_argument("--output-dir", type=Path, default=None)
    train.add_argument("--epochs", type=int, default=80)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--positive-weighting", action="store_true")
    train.add_argument("--bootstrap-iterations", type=int, default=200)

    predict = subparsers.add_parser("predict", help="Predict labels for new SMILES")
    predict.add_argument("--artifact", type=Path, required=True)
    predict.add_argument("--smiles", nargs="+", required=True)
    predict.add_argument("--top-k", type=int, default=10)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.command == "audit":
        report = audit_dataset(load_dataset(arguments.data))
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(report, arguments.output)
        print(json.dumps(report, indent=2))
        return

    if arguments.command == "split":
        result = make_splits(
            load_dataset(arguments.data),
            seed=arguments.seed,
            similarity_threshold=arguments.similarity_threshold,
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        result.assignments.to_parquet(arguments.output, index=False)
        save_json(result.summary, arguments.output.with_suffix(".summary.json"))
        print(json.dumps(result.summary, indent=2))
        return

    if arguments.command == "train":
        output_directory = arguments.output_dir or Path(
            f"artifacts/{arguments.model}-{arguments.split_column}"
        )
        metrics = train_and_evaluate(
            load_dataset(arguments.data),
            read_splits(arguments.splits),
            output_directory=output_directory,
            model_name=arguments.model,
            split_column=arguments.split_column,
            epochs=arguments.epochs,
            seed=arguments.seed,
            positive_weighting=arguments.positive_weighting,
            bootstrap_iterations=arguments.bootstrap_iterations,
        )
        headline = {
            key: metrics[key]
            for key in (
                "model",
                "split",
                "macro_auprc",
                "micro_auprc",
                "sample_f1",
                "expected_calibration_error",
            )
        }
        print(json.dumps(headline, indent=2))
        return

    artifact = ModelArtifact.load(arguments.artifact)
    print(
        json.dumps(
            predict_smiles(artifact, arguments.smiles, arguments.top_k),
            indent=2,
        )
    )
