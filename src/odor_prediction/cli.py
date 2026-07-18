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
DEFAULT_FRAGRANCE = Path("fragrance_dataset.parquet")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and use odor / fragrance mixture models."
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

    mixture = subparsers.add_parser(
        "mixture-train",
        help="Train set-of-graphs model to predict perfume accords",
    )
    mixture.add_argument("--molecules", type=Path, default=DEFAULT_DATA)
    mixture.add_argument("--fragrances", type=Path, default=DEFAULT_FRAGRANCE)
    mixture.add_argument(
        "--encoder",
        type=Path,
        default=Path("artifacts/gnn-cluster_split/model.joblib"),
    )
    mixture.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/mixture-accords")
    )
    mixture.add_argument(
        "--aggregator", choices=("deepsets", "attention"), default="deepsets"
    )
    mixture.add_argument("--epochs", type=int, default=30)
    mixture.add_argument("--batch-size", type=int, default=32)
    mixture.add_argument("--max-per-note", type=int, default=8)
    mixture.add_argument("--min-accord-support", type=int, default=200)
    mixture.add_argument("--learning-rate", type=float, default=1e-3)
    mixture.add_argument("--seed", type=int, default=42)

    mixture_predict = subparsers.add_parser(
        "mixture-predict",
        help="Predict main accords for a Top/Middle/Base note pyramid",
    )
    mixture_predict.add_argument(
        "--artifact",
        type=Path,
        default=Path("artifacts/mixture-accords/model.joblib"),
    )
    mixture_predict.add_argument("--molecules", type=Path, default=DEFAULT_DATA)
    mixture_predict.add_argument(
        "--top", type=str, default="", help='e.g. "bergamot, pink pepper"'
    )
    mixture_predict.add_argument(
        "--middle", type=str, default="", help='e.g. "rose, jasmine"'
    )
    mixture_predict.add_argument(
        "--base", type=str, default="", help='e.g. "sandalwood, vanilla"'
    )
    mixture_predict.add_argument("--top-k", type=int, default=10)
    mixture_predict.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON instead of a table",
    )

    recipe = subparsers.add_parser(
        "mixture-recipe",
        help="Suggest Top/Middle/Base notes for target accords",
    )
    recipe.add_argument(
        "--accords",
        type=str,
        required=True,
        help=(
            'Comma-separated target accords with optional weights, '
            'e.g. "oud:2, woody:1, floral:0.5"'
        ),
    )
    recipe.add_argument(
        "--artifact",
        type=Path,
        default=Path("artifacts/mixture-accords/model.joblib"),
        help="Forward mixture model artifact",
    )
    recipe.add_argument(
        "--inverse-artifact",
        type=Path,
        default=Path("artifacts/inverse-notes/model.joblib"),
        help="Inverse accords->notes model artifact",
    )
    recipe.add_argument("--molecules", type=Path, default=DEFAULT_DATA)
    recipe.add_argument("--fragrances", type=Path, default=DEFAULT_FRAGRANCE)
    recipe.add_argument("--max-top", type=int, default=3)
    recipe.add_argument("--max-middle", type=int, default=3)
    recipe.add_argument("--max-base", type=int, default=3)
    recipe.add_argument(
        "--n-recipes",
        type=int,
        default=5,
        help="How many diverse recipe alternatives to return",
    )
    recipe.add_argument("--beam-width", type=int, default=12)
    recipe.add_argument(
        "--references",
        type=int,
        default=5,
        help="How many real perfume reference recipes to show",
    )
    recipe.add_argument("--top-k", type=int, default=8)
    recipe.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON instead of a table",
    )

    inverse = subparsers.add_parser(
        "inverse-train",
        help="Train accords -> note-pyramid inverse model",
    )
    inverse.add_argument("--molecules", type=Path, default=DEFAULT_DATA)
    inverse.add_argument("--fragrances", type=Path, default=DEFAULT_FRAGRANCE)
    inverse.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/inverse-notes")
    )
    inverse.add_argument("--epochs", type=int, default=40)
    inverse.add_argument("--batch-size", type=int, default=256)
    inverse.add_argument("--max-notes", type=int, default=250)
    inverse.add_argument("--min-note-support", type=int, default=40)
    inverse.add_argument("--min-accord-support", type=int, default=200)
    inverse.add_argument("--learning-rate", type=float, default=1e-3)
    inverse.add_argument("--seed", type=int, default=42)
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

    if arguments.command == "mixture-train":
        from odor_prediction.mixture_training import train_mixture_model

        summary = train_mixture_model(
            molecule_path=arguments.molecules,
            fragrance_path=arguments.fragrances,
            encoder_artifact=arguments.encoder,
            output_directory=arguments.output_dir,
            min_accord_support=arguments.min_accord_support,
            max_per_note=arguments.max_per_note,
            aggregator=arguments.aggregator,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
            learning_rate=arguments.learning_rate,
            seed=arguments.seed,
        )
        headline = {
            key: summary[key]
            for key in (
                "model",
                "split",
                "n_train",
                "n_validation",
                "n_test",
                "macro_auprc",
                "micro_auprc",
                "sample_f1",
                "prevalence_macro_auprc",
                "best_val_macro_auprc",
            )
        }
        print(json.dumps(headline, indent=2))
        return

    if arguments.command == "mixture-predict":
        from odor_prediction.mixture_training import predict_perfume_accords

        result = predict_perfume_accords(
            top=arguments.top,
            middle=arguments.middle,
            base=arguments.base,
            artifact_path=arguments.artifact,
            molecule_path=arguments.molecules,
            top_k=arguments.top_k,
        )
        if arguments.json:
            print(json.dumps(result, indent=2))
        else:
            print(_format_mixture_predict_table(result))
        return

    if arguments.command == "inverse-train":
        from odor_prediction.inverse import train_inverse_model

        summary = train_inverse_model(
            molecule_path=arguments.molecules,
            fragrance_path=arguments.fragrances,
            output_directory=arguments.output_dir,
            max_notes=arguments.max_notes,
            min_note_support=arguments.min_note_support,
            min_accord_support=arguments.min_accord_support,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
            learning_rate=arguments.learning_rate,
            seed=arguments.seed,
        )
        headline = {
            key: summary[key]
            for key in (
                "model",
                "split",
                "n_notes",
                "n_accords",
                "test_macro_auprc",
                "best_val_macro_auprc",
                "test_per_position",
            )
        }
        print(json.dumps(headline, indent=2))
        return

    if arguments.command == "mixture-recipe":
        from odor_prediction.recipe_search import search_recipes

        result = search_recipes(
            accords=arguments.accords,
            forward_artifact=arguments.artifact,
            inverse_artifact=arguments.inverse_artifact,
            molecule_path=arguments.molecules,
            fragrance_path=arguments.fragrances,
            max_top=arguments.max_top,
            max_middle=arguments.max_middle,
            max_base=arguments.max_base,
            references=arguments.references,
            n_recipes=arguments.n_recipes,
            beam_width=arguments.beam_width,
            top_k_accords=arguments.top_k,
        )
        if arguments.json:
            printable = {
                key: value
                for key, value in result.items()
                if key != "available_accords"
            }
            print(json.dumps(printable, indent=2))
        else:
            print(_format_mixture_recipe_table(result))
        return

    artifact = ModelArtifact.load(arguments.artifact)
    print(
        json.dumps(
            predict_smiles(artifact, arguments.smiles, arguments.top_k),
            indent=2,
        )
    )


def _format_mixture_predict_table(result: dict) -> str:
    lines: list[str] = []
    if result.get("warning"):
        lines.append(result["warning"])
        return "\n".join(lines)

    lines.append(f"Molecules used: {result.get('n_molecules', 0)}")
    lines.append("")
    lines.append("Matched notes")
    lines.append(f"{'Position':<10} {'Note':<22} {'Labels':<28} Method")
    lines.append("-" * 72)
    for item in result.get("matched_notes", []):
        labels = ", ".join(item.get("labels", []))
        lines.append(
            f"{item.get('position', ''):<10} "
            f"{item.get('note', ''):<22} "
            f"{labels:<28} "
            f"{item.get('method', '')}"
        )

    evidence = result.get("trigger_evidence") or {}
    if evidence:
        lines.append("")
        lines.append(
            "Note-trigger evidence: "
            + ", ".join(f"{k}={v:.2f}" for k, v in sorted(evidence.items()))
        )

    lines.append("")
    lines.append("Predicted accords")
    lines.append(f"{'Accord':<16} {'Probability':>11}  Present")
    lines.append("-" * 40)
    for item in result.get("top_accords", []):
        present = "yes" if item.get("above_threshold") else ""
        lines.append(
            f"{item.get('accord', ''):<16} "
            f"{item.get('probability', 0.0):>11.3f}  "
            f"{present}"
        )
    return "\n".join(lines)


def _format_mixture_recipe_table(result: dict) -> str:
    lines: list[str] = []
    weights = result.get("weights") or {}
    if weights:
        target_bits = [
            f"{name}:{weights[name]:g}" if weights.get(name, 1.0) != 1.0 else name
            for name in result.get("targets", [])
        ]
        lines.append(f"Target accords: {', '.join(target_bits)}")
    else:
        lines.append(f"Target accords: {', '.join(result.get('targets', []))}")
    lines.append("")

    suggestions = result.get("suggestions") or (
        [result["suggestion"]] if result.get("suggestion") else []
    )
    for suggestion in suggestions:
        recipe = suggestion.get("recipe", {})
        rank = suggestion.get("rank", 1)
        lines.append(
            f"Recipe #{rank}  (forward score {suggestion.get('target_score', 0.0):.3f})"
        )
        lines.append(f"  Top:    {', '.join(recipe.get('top', [])) or '(none)'}")
        lines.append(f"  Middle: {', '.join(recipe.get('middle', [])) or '(none)'}")
        lines.append(f"  Base:   {', '.join(recipe.get('base', [])) or '(none)'}")
        target_bits = [
            f"{name}={probability:.2f}"
            for name, probability in suggestion.get(
                "target_probabilities", {}
            ).items()
        ]
        lines.append(f"  Targets: {', '.join(target_bits)}")
        profile = ", ".join(
            f"{item['accord']} {item['probability']:.2f}"
            for item in suggestion.get("predicted_accords", [])[:5]
        )
        lines.append(f"  Profile: {profile}")
        lines.append("")

    references = result.get("references", [])
    if references:
        lines.append("Real perfume references")
        for index, item in enumerate(references, start=1):
            matched = len(item.get("matched_targets", []))
            total = len(result.get("targets", []))
            lines.append(
                f"{index}. {item.get('perfume')} ({item.get('brand')})  "
                f"match {matched}/{total}  rating {item.get('rating', 0.0):.2f}"
            )
            lines.append(f"   Accords: {', '.join(item.get('accords', []))}")
            lines.append(f"   Top:    {item.get('top', '')}")
            lines.append(f"   Middle: {item.get('middle', '')}")
            lines.append(f"   Base:   {item.get('base', '')}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
