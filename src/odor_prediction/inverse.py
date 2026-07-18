"""Inverse model: target accords -> note probabilities per pyramid position."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from odor_prediction.formulation import (
    ACCORD_COLUMNS,
    NOTE_COLUMNS,
    NoteMapper,
    accord_targets,
    accord_vocabulary,
    brand_disjoint_split,
    load_frames,
    split_notes,
)


@dataclass
class PositionPriors:
    """P(position | note) estimated from the fragrance corpus."""

    notes: tuple[str, ...]
    # shape [n_notes, 3] columns = top, middle, base
    probabilities: np.ndarray

    def prior(self, note: str, position: str) -> float:
        if note not in self.notes:
            return 1.0 / 3.0
        index = self.notes.index(note)
        column = {"top": 0, "middle": 1, "base": 2}[position]
        return float(self.probabilities[index, column])


def build_note_vocabulary(
    fragrances: pd.DataFrame,
    mapper: NoteMapper,
    max_notes: int = 250,
    min_support: int = 40,
) -> list[str]:
    counts: Counter[str] = Counter()
    for column in NOTE_COLUMNS:
        for cell in fragrances[column]:
            for note in split_notes(cell):
                key = note.lower()
                if mapper.match_note(key).method == "unmatched":
                    continue
                counts[key] += 1
    return [
        note
        for note, support in counts.most_common()
        if support >= min_support
    ][:max_notes]


def build_position_priors(
    fragrances: pd.DataFrame, note_vocabulary: list[str]
) -> PositionPriors:
    index = {note: i for i, note in enumerate(note_vocabulary)}
    counts = np.zeros((len(note_vocabulary), 3), dtype=np.float64)
    for column, position in zip(NOTE_COLUMNS, range(3), strict=True):
        for cell in fragrances[column]:
            for note in split_notes(cell):
                key = note.lower()
                if key in index:
                    counts[index[key], position] += 1
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    # Laplace smoothing so rare position placements are not zeroed out.
    probabilities = (counts + 1.0) / (totals + 3.0)
    return PositionPriors(notes=tuple(note_vocabulary), probabilities=probabilities)


def note_targets(
    fragrances: pd.DataFrame, note_vocabulary: list[str]
) -> dict[str, np.ndarray]:
    index = {note: i for i, note in enumerate(note_vocabulary)}
    outputs = {
        "top": np.zeros((len(fragrances), len(note_vocabulary)), dtype=np.float32),
        "middle": np.zeros((len(fragrances), len(note_vocabulary)), dtype=np.float32),
        "base": np.zeros((len(fragrances), len(note_vocabulary)), dtype=np.float32),
    }
    for row_index, (_, row) in enumerate(fragrances.iterrows()):
        for column, position in zip(NOTE_COLUMNS, ("top", "middle", "base"), strict=True):
            for note in split_notes(row[column]):
                key = note.lower()
                if key in index:
                    outputs[position][row_index, index[key]] = 1.0
    return outputs


class InverseNoteModel(nn.Module):
    """Shared MLP trunk with three multilabel note heads (top/middle/base)."""

    def __init__(
        self,
        n_accords: int,
        n_notes: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(n_accords, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleDict(
            {
                "top": nn.Linear(hidden_dim, n_notes),
                "middle": nn.Linear(hidden_dim, n_notes),
                "base": nn.Linear(hidden_dim, n_notes),
            }
        )

    def forward(self, accords: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.trunk(accords)
        return {position: head(hidden) for position, head in self.heads.items()}


@dataclass
class InverseArtifact:
    model_state: dict[str, Any]
    accord_vocabulary: list[str]
    note_vocabulary: list[str]
    position_priors: PositionPriors
    hidden_dim: int = 256
    dropout: float = 0.2

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "InverseArtifact":
        artifact = joblib.load(path)
        if not isinstance(artifact, cls):
            raise TypeError("Not an InverseArtifact")
        return artifact

    def build_model(self) -> InverseNoteModel:
        model = InverseNoteModel(
            n_accords=len(self.accord_vocabulary),
            n_notes=len(self.note_vocabulary),
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )
        model.load_state_dict(self.model_state)
        model.eval()
        return model


def _macro_auprc(targets: np.ndarray, probabilities: np.ndarray) -> float:
    values = []
    for column in range(targets.shape[1]):
        if 0 < targets[:, column].sum() < len(targets):
            values.append(
                average_precision_score(targets[:, column], probabilities[:, column])
            )
    return float(np.mean(values)) if values else float("nan")


def train_inverse_model(
    molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
    fragrance_path: str | Path = "fragrance_dataset.parquet",
    output_directory: str | Path = "artifacts/inverse-notes",
    max_notes: int = 250,
    min_note_support: int = 40,
    min_accord_support: int = 200,
    epochs: int = 40,
    batch_size: int = 256,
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
    mapper = NoteMapper.from_molecules(molecules)
    accord_vocab = accord_vocabulary(fragrances, min_support=min_accord_support)
    note_vocab = build_note_vocabulary(
        fragrances, mapper, max_notes=max_notes, min_support=min_note_support
    )
    priors = build_position_priors(fragrances, note_vocab)
    x = accord_targets(fragrances, accord_vocab)
    y = note_targets(fragrances, note_vocab)

    def subset(name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        mask = splits == name
        return x[mask], {position: values[mask] for position, values in y.items()}

    train_x, train_y = subset("train")
    val_x, val_y = subset("validation")
    test_x, test_y = subset("test")

    model = InverseNoteModel(
        n_accords=len(accord_vocab), n_notes=len(note_vocab)
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        TensorDataset(
            torch.as_tensor(train_x),
            torch.as_tensor(train_y["top"]),
            torch.as_tensor(train_y["middle"]),
            torch.as_tensor(train_y["base"]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    best_score = -float("inf")
    best_state = None
    history: list[dict[str, float]] = []
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        batches = 0
        for accords, top, middle, base in train_loader:
            accords = accords.to(device)
            targets = {
                "top": top.to(device),
                "middle": middle.to(device),
                "base": base.to(device),
            }
            optimizer.zero_grad()
            logits = model(accords)
            loss = sum(
                criterion(logits[position], targets[position])
                for position in ("top", "middle", "base")
            )
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            batches += 1

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.as_tensor(val_x, device=device))
            val_probs = {
                position: torch.sigmoid(val_logits[position]).cpu().numpy()
                for position in ("top", "middle", "base")
            }
        scores = {
            position: _macro_auprc(val_y[position], val_probs[position])
            for position in ("top", "middle", "base")
        }
        score = float(np.mean(list(scores.values())))
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / max(batches, 1),
                "val_macro_auprc": score,
                **{f"val_{position}": value for position, value in scores.items()},
            }
        )
        print(
            f"inverse epoch {epoch:02d}  loss={history[-1]['train_loss']:.4f}  "
            f"val_macro_auprc={score:.4f}",
            flush=True,
        )
        if score > best_score + 1e-4:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                print("inverse early stopping", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.as_tensor(test_x, device=device))
        test_probs = {
            position: torch.sigmoid(test_logits[position]).cpu().numpy()
            for position in ("top", "middle", "base")
        }
    test_scores = {
        position: _macro_auprc(test_y[position], test_probs[position])
        for position in ("top", "middle", "base")
    }

    artifact = InverseArtifact(
        model_state={key: value.cpu() for key, value in model.state_dict().items()},
        accord_vocabulary=accord_vocab,
        note_vocabulary=note_vocab,
        position_priors=priors,
    )
    artifact.save(output_directory / "model.joblib")
    summary = {
        "model": "inverse-notes",
        "split": "brand_disjoint",
        "n_train": int((splits == "train").sum()),
        "n_validation": int((splits == "validation").sum()),
        "n_test": int((splits == "test").sum()),
        "n_accords": len(accord_vocab),
        "n_notes": len(note_vocab),
        "best_val_macro_auprc": best_score,
        "test_macro_auprc": float(np.mean(list(test_scores.values()))),
        "test_per_position": test_scores,
        "history": history,
    }
    (output_directory / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def predict_note_scores(
    artifact: InverseArtifact,
    target_accords: list[str],
    model: InverseNoteModel | None = None,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Return per-position note probabilities for a multi-hot target accord set."""
    model = model or artifact.build_model()
    model.to(device)
    model.eval()
    vector = np.zeros(len(artifact.accord_vocabulary), dtype=np.float32)
    index = {name: i for i, name in enumerate(artifact.accord_vocabulary)}
    for accord in target_accords:
        if accord in index:
            vector[index[accord]] = 1.0
    with torch.no_grad():
        logits = model(torch.as_tensor(vector, device=device).unsqueeze(0))
        return {
            position: torch.sigmoid(logits[position]).cpu().numpy()[0]
            for position in ("top", "middle", "base")
        }
