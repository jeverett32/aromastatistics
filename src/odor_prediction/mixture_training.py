"""Train the set-of-graphs mixture model to predict perfume accords."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch_geometric.loader import DataLoader as GraphDataLoader

from odor_prediction.baselines import ModelArtifact
from odor_prediction.chem import global_descriptors
from odor_prediction.formulation import (
    NoteMapper,
    accord_targets,
    accord_vocabulary,
    brand_disjoint_split,
    load_frames,
    perfume_molecule_bag,
)
from odor_prediction.graph import OdorGINE, smiles_to_graph
from odor_prediction.metrics import evaluate_multilabel, tune_thresholds
from odor_prediction.mixture import POSITION_INDEX, MixtureAccordModel


@dataclass
class PerfumeExample:
    perfume_id: int
    brand: str
    smiles: list[str]
    positions: list[int]
    target: np.ndarray


class PerfumeBagDataset(Dataset):
    def __init__(
        self,
        examples: list[PerfumeExample],
        embedding_table: dict[str, torch.Tensor],
    ):
        self.examples = examples
        self.embedding_table = embedding_table

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        embeddings = torch.stack(
            [self.embedding_table[smiles] for smiles in example.smiles]
        )
        return {
            "embeddings": embeddings,
            "positions": torch.tensor(example.positions, dtype=torch.long),
            "target": torch.as_tensor(example.target, dtype=torch.float32),
            "perfume_id": example.perfume_id,
        }


def _collate_embedding_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    embeddings: list[torch.Tensor] = []
    positions: list[torch.Tensor] = []
    perfume_index: list[int] = []
    targets: list[torch.Tensor] = []
    for row, item in enumerate(batch):
        embeddings.append(item["embeddings"])
        positions.append(item["positions"])
        perfume_index.extend([row] * item["embeddings"].size(0))
        targets.append(item["target"])
    return {
        "embeddings": torch.cat(embeddings, dim=0),
        "positions": torch.cat(positions, dim=0),
        "perfume_index": torch.tensor(perfume_index, dtype=torch.long),
        "targets": torch.stack(targets, dim=0),
    }


def _macro_auprc(targets: np.ndarray, probabilities: np.ndarray) -> float:
    values = []
    for column in range(targets.shape[1]):
        if 0 < targets[:, column].sum() < len(targets):
            values.append(
                average_precision_score(targets[:, column], probabilities[:, column])
            )
    return float(np.mean(values)) if values else float("nan")


def load_pretrained_encoder(
    artifact_path: str | Path, device: str = "cpu"
) -> tuple[OdorGINE, np.ndarray, np.ndarray]:
    """Load OdorGINE weights and descriptor normalization from a GNN artifact."""
    artifact = ModelArtifact.load(artifact_path)
    gine = artifact.model
    network: OdorGINE = gine.network
    # Older checkpoints predate hidden_dim / global_feature_dim attributes.
    if not hasattr(network, "hidden_dim"):
        network.hidden_dim = network.atom_encoder.embeddings[0].embedding_dim
    if not hasattr(network, "global_feature_dim"):
        network.global_feature_dim = (
            network.head[0].in_features - network.hidden_dim * 3
        )
    network.eval()
    network.to(device)
    return network, gine.descriptor_mean, gine.descriptor_scale


def build_perfume_examples(
    fragrances: pd.DataFrame,
    mapper: NoteMapper,
    vocabulary: list[str],
    max_per_note: int,
) -> list[PerfumeExample]:
    targets = accord_targets(fragrances, vocabulary)
    examples: list[PerfumeExample] = []
    for index, (_, row) in enumerate(fragrances.iterrows()):
        bag = perfume_molecule_bag(row, mapper, max_per_note=max_per_note)
        seen: dict[str, int] = {}
        smiles: list[str] = []
        positions: list[int] = []
        for position, _note, smi in bag:
            if smi in seen:
                continue
            seen[smi] = 1
            smiles.append(smi)
            positions.append(POSITION_INDEX.get(position, 0))
        if not smiles:
            continue
        brand = str(row.get("Brand", "unknown")).strip().lower() or "unknown"
        examples.append(
            PerfumeExample(
                perfume_id=int(index),
                brand=brand,
                smiles=smiles,
                positions=positions,
                target=targets[index],
            )
        )
    return examples


def precompute_embeddings(
    smiles: list[str],
    encoder: OdorGINE,
    descriptor_mean: np.ndarray,
    descriptor_scale: np.ndarray,
    batch_size: int = 128,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Encode every unique SMILES once with the frozen molecule GNN."""
    if not smiles:
        return {}
    descriptors = global_descriptors(smiles)
    descriptors = (descriptors - descriptor_mean) / descriptor_scale
    graphs = [
        smiles_to_graph(value, molecule_id=index, graph_features=descriptors[index])
        for index, value in enumerate(smiles)
    ]
    loader = GraphDataLoader(graphs, batch_size=batch_size, shuffle=False)
    encoder.eval()
    encoder.to(device)
    table: dict[str, torch.Tensor] = {}
    offset = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            encoded = encoder.encode(batch).cpu()
            for row in range(encoded.size(0)):
                table[smiles[offset + row]] = encoded[row].float()
            offset += encoded.size(0)
    return table


def _predict_loader(
    model: MixtureAccordModel, loader: DataLoader, device: str
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    outputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            logits = model.forward_from_embeddings(
                batch["embeddings"].to(device),
                batch["perfume_index"].to(device),
                batch["positions"].to(device),
            )
            outputs.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(batch["targets"].numpy())
    return np.concatenate(targets), np.concatenate(outputs)


def predict_perfume_accords(
    top: str = "",
    middle: str = "",
    base: str = "",
    artifact_path: str | Path = "artifacts/mixture-accords/model.joblib",
    molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
    top_k: int = 10,
    device: str | None = None,
) -> dict[str, Any]:
    """Predict main-accord probabilities for a Top/Middle/Base note pyramid."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = joblib.load(artifact_path)
    vocabulary: list[str] = list(checkpoint["vocabulary"])
    max_per_note = int(checkpoint.get("max_per_note", 8))
    aggregator = checkpoint.get("aggregator", "deepsets")

    molecules = pd.read_parquet(molecule_path)
    mapper = NoteMapper.from_molecules(molecules)
    row = pd.Series({"Top": top, "Middle": middle, "Base": base})
    bag = perfume_molecule_bag(row, mapper, max_per_note=max_per_note)
    seen: dict[str, int] = {}
    smiles: list[str] = []
    positions: list[int] = []
    matched_notes: list[dict[str, Any]] = []
    for position, note, smi in bag:
        match = mapper.match_note(note)
        if not any(item["note"] == note and item["position"] == position for item in matched_notes):
            matched_notes.append(
                {
                    "position": position,
                    "note": note,
                    "labels": list(match.labels),
                    "method": match.method,
                }
            )
        if smi in seen:
            continue
        seen[smi] = 1
        smiles.append(smi)
        positions.append(POSITION_INDEX.get(position, 0))

    if not smiles:
        return {
            "n_molecules": 0,
            "matched_notes": matched_notes,
            "accords": [],
            "warning": "No notes mapped to molecules; check note spelling.",
        }

    encoder, descriptor_mean, descriptor_scale = load_pretrained_encoder(
        checkpoint["encoder_artifact"], device=device
    )
    embedding_table = precompute_embeddings(
        smiles, encoder, descriptor_mean, descriptor_scale, device=device
    )
    model = MixtureAccordModel(
        encoder=encoder,
        num_accords=len(vocabulary),
        aggregator=aggregator,
        freeze_encoder=True,
        projection_dim=int(checkpoint.get("projection_dim", 256)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    embeddings = torch.stack([embedding_table[smi] for smi in smiles]).to(device)
    perfume_index = torch.zeros(len(smiles), dtype=torch.long, device=device)
    position_tensor = torch.tensor(positions, dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model.forward_from_embeddings(
            embeddings, perfume_index, position_tensor
        )
        probabilities = torch.sigmoid(logits).cpu().numpy()[0]

    from odor_prediction.accord_triggers import apply_hybrid_boost, trigger_evidence

    note_names = [item["note"] for item in matched_notes]
    breakdown = apply_hybrid_boost(probabilities, vocabulary, note_names)
    evidence = trigger_evidence(note_names)
    probabilities = breakdown.final

    thresholds = checkpoint.get("thresholds")
    ranked = sorted(
        (
            {
                "accord": name,
                "probability": float(breakdown.final[index]),
                "chemistry_probability": float(breakdown.chemistry[index]),
                "name_boost": float(breakdown.name_boost[index]),
                "source": breakdown.source[index],
                "above_threshold": bool(
                    thresholds is not None
                    and breakdown.final[index] >= float(thresholds[index])
                ),
            }
            for index, name in enumerate(vocabulary)
        ),
        key=lambda item: -item["probability"],
    )
    return {
        "n_molecules": len(smiles),
        "matched_notes": matched_notes,
        "trigger_evidence": evidence,
        "top_accords": ranked[:top_k],
        "accords": ranked,
    }


def train_mixture_model(
    molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
    fragrance_path: str | Path = "fragrance_dataset.parquet",
    encoder_artifact: str | Path = "artifacts/gnn-cluster_split/model.joblib",
    output_directory: str | Path = "artifacts/mixture-accords",
    min_accord_support: int = 200,
    max_per_note: int = 8,
    aggregator: str = "deepsets",
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> dict[str, Any]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    molecules, fragrances = load_frames(molecule_path, fragrance_path)
    fragrances = fragrances.reset_index(drop=True)
    splits = brand_disjoint_split(fragrances, seed=seed)
    fragrances = fragrances.assign(brand_split=splits)

    mapper = NoteMapper.from_molecules(molecules)
    vocabulary = accord_vocabulary(fragrances, min_support=min_accord_support)
    examples = build_perfume_examples(
        fragrances, mapper, vocabulary, max_per_note=max_per_note
    )
    split_by_id = {
        int(index): split for index, split in enumerate(fragrances["brand_split"])
    }
    partitioned = {
        name: [ex for ex in examples if split_by_id[ex.perfume_id] == name]
        for name in ("train", "validation", "test")
    }

    unique_smiles = sorted({smi for ex in examples for smi in ex.smiles})
    encoder, descriptor_mean, descriptor_scale = load_pretrained_encoder(
        encoder_artifact, device=device
    )
    embedding_table = precompute_embeddings(
        unique_smiles,
        encoder,
        descriptor_mean,
        descriptor_scale,
        device=device,
    )

    train_loader = DataLoader(
        PerfumeBagDataset(partitioned["train"], embedding_table),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_embedding_batch,
    )
    validation_loader = DataLoader(
        PerfumeBagDataset(partitioned["validation"], embedding_table),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_embedding_batch,
    )
    test_loader = DataLoader(
        PerfumeBagDataset(partitioned["test"], embedding_table),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_embedding_batch,
    )

    model = MixtureAccordModel(
        encoder=encoder,
        num_accords=len(vocabulary),
        aggregator=aggregator,
        freeze_encoder=True,
    ).to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    # Mild positive weighting for rare accords.
    train_targets = np.stack([ex.target for ex in partitioned["train"]])
    positives = train_targets.sum(axis=0)
    weights = np.clip(
        (len(train_targets) - positives) / np.maximum(positives, 1.0), 1.0, 8.0
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.as_tensor(weights, dtype=torch.float32, device=device)
    )

    history: list[dict[str, float]] = []
    best_score = -float("inf")
    best_state = None
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model.forward_from_embeddings(
                batch["embeddings"].to(device),
                batch["perfume_index"].to(device),
                batch["positions"].to(device),
            )
            loss = criterion(logits, batch["targets"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += float(loss.detach())
            batches += 1

        val_targets, val_probs = _predict_loader(model, validation_loader, device)
        val_score = _macro_auprc(val_targets, val_probs)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(batches, 1),
                "val_macro_auprc": val_score,
            }
        )
        print(
            f"epoch {epoch:02d}  loss={history[-1]['train_loss']:.4f}  "
            f"val_macro_auprc={val_score:.4f}",
            flush=True,
        )
        if val_score > best_score + 1e-4:
            best_score = val_score
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                print("early stopping", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_targets, val_probs = _predict_loader(model, validation_loader, device)
    thresholds = tune_thresholds(val_targets, val_probs)
    test_targets, test_probs = _predict_loader(model, test_loader, device)
    metrics = evaluate_multilabel(
        test_targets, test_probs, vocabulary, thresholds=thresholds
    )
    prevalence = train_targets.mean(axis=0)
    prevalence_probs = np.tile(prevalence, (len(test_targets), 1))
    prevalence_metrics = evaluate_multilabel(
        test_targets, prevalence_probs, vocabulary
    )

    summary = {
        "model": f"mixture-{aggregator}",
        "split": "brand_disjoint",
        "n_train": len(partitioned["train"]),
        "n_validation": len(partitioned["validation"]),
        "n_test": len(partitioned["test"]),
        "n_accords": len(vocabulary),
        "accords": vocabulary,
        "max_per_note": max_per_note,
        "unique_molecules_encoded": len(unique_smiles),
        "encoder_artifact": str(encoder_artifact),
        "freeze_encoder": True,
        "macro_auprc": metrics["macro_auprc"],
        "micro_auprc": metrics["micro_auprc"],
        "sample_f1": metrics["sample_f1"],
        "prevalence_macro_auprc": prevalence_metrics["macro_auprc"],
        "prevalence_micro_auprc": prevalence_metrics["micro_auprc"],
        "prevalence_sample_f1": prevalence_metrics["sample_f1"],
        "best_val_macro_auprc": best_score,
        "history": history,
        "metrics": metrics,
    }

    # Persist a CPU-side checkpoint usable for later inference.
    model.cpu()
    checkpoint = {
        "state_dict": model.state_dict(),
        "vocabulary": vocabulary,
        "aggregator": aggregator,
        "projection_dim": 256,
        "encoder_artifact": str(encoder_artifact),
        "descriptor_mean": descriptor_mean,
        "descriptor_scale": descriptor_scale,
        "thresholds": thresholds,
        "max_per_note": max_per_note,
    }
    joblib.dump(checkpoint, output_directory / "model.joblib")
    (output_directory / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    pd.DataFrame(
        {
            "perfume_id": [ex.perfume_id for ex in partitioned["test"]],
            "brand": [ex.brand for ex in partitioned["test"]],
            **{
                f"y_{name}": test_targets[:, index]
                for index, name in enumerate(vocabulary)
            },
            **{
                f"p_{name}": test_probs[:, index]
                for index, name in enumerate(vocabulary)
            },
        }
    ).to_parquet(output_directory / "test_predictions.parquet", index=False)
    fragrances[["Perfume", "Brand", "brand_split"]].to_parquet(
        output_directory / "splits.parquet", index=False
    )
    return summary
