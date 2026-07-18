"""Inverse recipe search: target accords -> suggested Top/Middle/Base notes.

Uses the trained forward mixture model as a scorer and greedily assembles a
note pyramid that maximizes the predicted probabilities of the requested
accords. Also retrieves real fragrances whose listed accords match the
targets, as grounded reference recipes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from odor_prediction.formulation import (
    ACCORD_COLUMNS,
    NOTE_COLUMNS,
    NoteMapper,
    perfume_molecule_bag,
    split_notes,
)
from odor_prediction.mixture import POSITION_INDEX, MixtureAccordModel
from odor_prediction.mixture_training import (
    load_pretrained_encoder,
    precompute_embeddings,
)


@dataclass
class NotePyramid:
    top: list[str] = field(default_factory=list)
    middle: list[str] = field(default_factory=list)
    base: list[str] = field(default_factory=list)

    def as_series(self) -> pd.Series:
        return pd.Series(
            {
                "Top": ", ".join(self.top),
                "Middle": ", ".join(self.middle),
                "Base": ", ".join(self.base),
            }
        )

    def copy(self) -> "NotePyramid":
        return NotePyramid(list(self.top), list(self.middle), list(self.base))

    def add(self, position: str, note: str) -> None:
        getattr(self, position).append(note)

    def notes_for(self, position: str) -> list[str]:
        return getattr(self, position)


class RecipeSearcher:
    """Score note pyramids with the frozen mixture model and search recipes."""

    def __init__(
        self,
        artifact_path: str | Path = "artifacts/mixture-accords/model.joblib",
        molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
        fragrance_path: str | Path = "fragrance_dataset.parquet",
        candidates_per_position: int = 80,
        min_note_support: int = 30,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint = joblib.load(artifact_path)
        self.vocabulary: list[str] = list(self.checkpoint["vocabulary"])
        self.accord_index = {name: i for i, name in enumerate(self.vocabulary)}
        self.thresholds = self.checkpoint.get("thresholds")
        self.max_per_note = int(self.checkpoint.get("max_per_note", 8))
        self.aggregator = self.checkpoint.get("aggregator", "deepsets")

        self.molecules = pd.read_parquet(molecule_path)
        self.fragrances = pd.read_parquet(fragrance_path).reset_index(drop=True)
        self.mapper = NoteMapper.from_molecules(self.molecules)

        encoder, descriptor_mean, descriptor_scale = load_pretrained_encoder(
            self.checkpoint["encoder_artifact"], device=self.device
        )
        self.model = MixtureAccordModel(
            encoder=encoder,
            num_accords=len(self.vocabulary),
            aggregator=self.aggregator,
            freeze_encoder=True,
            projection_dim=int(self.checkpoint.get("projection_dim", 256)),
        )
        self.model.load_state_dict(self.checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.candidates = self._build_candidates(
            candidates_per_position, min_note_support
        )
        unique_smiles = sorted(
            {
                smi
                for notes in self.candidates.values()
                for note in notes
                for smi in self.mapper.note_to_smiles(
                    note, max_per_note=self.max_per_note
                )
            }
        )
        self.embedding_table = precompute_embeddings(
            unique_smiles,
            encoder,
            descriptor_mean,
            descriptor_scale,
            device=self.device,
        )

    def _build_candidates(
        self, per_position: int, min_support: int
    ) -> dict[str, list[str]]:
        counts = {position: Counter() for position in ("top", "middle", "base")}
        for _, row in self.fragrances.iterrows():
            for column, position in zip(NOTE_COLUMNS, counts, strict=True):
                for note in split_notes(row[column]):
                    key = note.lower()
                    if self.mapper.match_note(key).method == "unmatched":
                        continue
                    counts[position][key] += 1
        return {
            position: [
                note
                for note, support in counter.most_common()
                if support >= min_support
            ][:per_position]
            for position, counter in counts.items()
        }

    def resolve_targets(self, accords: list[str]) -> list[str]:
        resolved = []
        unknown = []
        for raw in accords:
            name = raw.strip().lower()
            if not name:
                continue
            if name in self.accord_index:
                resolved.append(name)
                continue
            # soft match: substring / prefix against vocabulary
            hits = [v for v in self.vocabulary if name in v or v in name]
            if len(hits) == 1:
                resolved.append(hits[0])
            else:
                unknown.append(raw.strip())
        if unknown:
            available = ", ".join(self.vocabulary)
            raise ValueError(
                f"Unknown accords: {unknown}. Available: {available}"
            )
        if not resolved:
            raise ValueError("Provide at least one target accord")
        return resolved

    def score_pyramid(self, pyramid: NotePyramid) -> np.ndarray:
        bag = perfume_molecule_bag(
            pyramid.as_series(), self.mapper, max_per_note=self.max_per_note
        )
        seen: set[str] = set()
        embeddings: list[torch.Tensor] = []
        positions: list[int] = []
        for position, _note, smiles in bag:
            if smiles in seen or smiles not in self.embedding_table:
                continue
            seen.add(smiles)
            embeddings.append(self.embedding_table[smiles])
            positions.append(POSITION_INDEX.get(position, 0))
        if not embeddings:
            return np.zeros(len(self.vocabulary), dtype=np.float32)
        stacked = torch.stack(embeddings).to(self.device)
        perfume_index = torch.zeros(len(embeddings), dtype=torch.long, device=self.device)
        position_tensor = torch.tensor(positions, dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model.forward_from_embeddings(
                stacked, perfume_index, position_tensor
            )
            return torch.sigmoid(logits).cpu().numpy()[0]

    def target_score(self, probabilities: np.ndarray, targets: list[str]) -> float:
        indices = [self.accord_index[name] for name in targets]
        return float(probabilities[indices].mean())

    def rank_accords(self, probabilities: np.ndarray, top_k: int = 8) -> list[dict[str, Any]]:
        ranked = sorted(
            (
                {
                    "accord": name,
                    "probability": float(probabilities[index]),
                    "above_threshold": bool(
                        self.thresholds is not None
                        and probabilities[index] >= float(self.thresholds[index])
                    ),
                }
                for index, name in enumerate(self.vocabulary)
            ),
            key=lambda item: -item["probability"],
        )
        return ranked[:top_k]

    def greedy_recipe(
        self,
        targets: list[str],
        max_top: int = 3,
        max_middle: int = 3,
        max_base: int = 3,
    ) -> dict[str, Any]:
        """Greedily add notes that most improve mean target-accord probability."""
        pyramid = NotePyramid()
        history: list[dict[str, Any]] = []
        schedule = (
            [("top", max_top)] + [("middle", max_middle)] + [("base", max_base)]
        )
        used_notes: set[str] = set()
        for position, limit in schedule:
            for _ in range(limit):
                best_note = None
                best_score = -1.0
                best_probs = None
                for note in self.candidates[position]:
                    if note in used_notes:
                        continue
                    trial = pyramid.copy()
                    trial.add(position, note)
                    probs = self.score_pyramid(trial)
                    score = self.target_score(probs, targets)
                    if score > best_score + 1e-6:
                        best_score = score
                        best_note = note
                        best_probs = probs
                if best_note is None or best_probs is None:
                    break
                # After the first note in a position, stop when gains flatten.
                # Always allow the first note of each layer so middle/base are
                # not skipped just because top already scored well.
                if pyramid.notes_for(position):
                    current = self.score_pyramid(pyramid)
                    current_score = self.target_score(current, targets)
                    if best_score < current_score + 0.005:
                        break
                pyramid.add(position, best_note)
                used_notes.add(best_note)
                history.append(
                    {
                        "position": position,
                        "note": best_note,
                        "target_score": best_score,
                    }
                )

        probabilities = self.score_pyramid(pyramid)
        return {
            "method": "greedy_model_search",
            "targets": targets,
            "target_score": self.target_score(probabilities, targets),
            "recipe": {
                "top": pyramid.top,
                "middle": pyramid.middle,
                "base": pyramid.base,
            },
            "build_steps": history,
            "predicted_accords": self.rank_accords(probabilities),
            "target_probabilities": {
                name: float(probabilities[self.accord_index[name]]) for name in targets
            },
        }

    def retrieve_references(
        self, targets: list[str], limit: int = 5
    ) -> list[dict[str, Any]]:
        """Real fragrances whose listed main accords best match the targets."""
        target_set = set(targets)
        records: list[dict[str, Any]] = []
        for _, row in self.fragrances.iterrows():
            listed = []
            for column in ACCORD_COLUMNS:
                value = row[column]
                if isinstance(value, str) and value.strip() and value.strip().lower() != "nan":
                    listed.append(value.strip().lower())
            listed_set = set(listed)
            if not listed_set:
                continue
            hit = listed_set & target_set
            if not hit:
                continue
            recall = len(hit) / len(target_set)
            precision = len(hit) / len(listed_set)
            rating = row.get("Rating Value")
            try:
                rating_value = float(str(rating).replace(",", "."))
            except (TypeError, ValueError):
                rating_value = 0.0
            try:
                rating_count = int(row.get("Rating Count") or 0)
            except (TypeError, ValueError):
                rating_count = 0
            records.append(
                {
                    "perfume": row.get("Perfume"),
                    "brand": row.get("Brand"),
                    "accords": listed,
                    "matched_targets": sorted(hit),
                    "recall": recall,
                    "precision": precision,
                    "rating": rating_value,
                    "rating_count": rating_count,
                    "top": row.get("Top") if isinstance(row.get("Top"), str) else "",
                    "middle": row.get("Middle") if isinstance(row.get("Middle"), str) else "",
                    "base": row.get("Base") if isinstance(row.get("Base"), str) else "",
                }
            )
        records.sort(
            key=lambda item: (
                -item["recall"],
                -item["precision"],
                -item["rating"],
                -item["rating_count"],
            )
        )
        return records[:limit]


def search_recipes(
    accords: list[str] | str,
    artifact_path: str | Path = "artifacts/mixture-accords/model.joblib",
    molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
    fragrance_path: str | Path = "fragrance_dataset.parquet",
    max_top: int = 3,
    max_middle: int = 3,
    max_base: int = 3,
    references: int = 5,
    candidates_per_position: int = 80,
    top_k_accords: int = 8,
) -> dict[str, Any]:
    if isinstance(accords, str):
        accords = [part.strip() for part in accords.split(",") if part.strip()]
    searcher = RecipeSearcher(
        artifact_path=artifact_path,
        molecule_path=molecule_path,
        fragrance_path=fragrance_path,
        candidates_per_position=candidates_per_position,
    )
    targets = searcher.resolve_targets(accords)
    suggestion = searcher.greedy_recipe(
        targets, max_top=max_top, max_middle=max_middle, max_base=max_base
    )
    suggestion["predicted_accords"] = searcher.rank_accords(
        searcher.score_pyramid(
            NotePyramid(
                suggestion["recipe"]["top"],
                suggestion["recipe"]["middle"],
                suggestion["recipe"]["base"],
            )
        ),
        top_k=top_k_accords,
    )
    return {
        "targets": targets,
        "suggestion": suggestion,
        "references": searcher.retrieve_references(targets, limit=references),
        "available_accords": searcher.vocabulary,
    }
