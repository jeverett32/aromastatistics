"""Fragrantica-derived market-gender evidence for note pyramids.

The source ``Gender`` field describes how fragrances are marketed on
Fragrantica. It is not an intrinsic physical or sensory property of a smell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from odor_prediction.formulation import NOTE_COLUMNS, split_notes

GENDERS = ("men", "women", "unisex")
GENDER_RANKING_WEIGHT = 0.25


def normalize_gender(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized not in GENDERS:
        raise ValueError(
            f"Unknown gender {value!r}; expected one of {', '.join(GENDERS)}"
        )
    return normalized


def _normalize_note(note: str) -> str:
    return " ".join(note.lower().strip().split())


@dataclass(frozen=True)
class GenderAssessment:
    predicted: str
    probabilities: dict[str, float]
    evidence_features: int
    total_features: int
    evidence_support: int

    def as_dict(self, requested: str | None = None) -> dict:
        requested = normalize_gender(requested)
        result = {
            "basis": "Fragrantica market-gender note-position associations",
            "predicted": self.predicted,
            "probabilities": self.probabilities,
            "evidence_features": self.evidence_features,
            "total_features": self.total_features,
            "evidence_support": self.evidence_support,
        }
        if requested is not None:
            result["requested"] = requested
            result["requested_probability"] = self.probabilities[requested]
        return result


@dataclass
class GenderEvidenceModel:
    """Presence-only Naive Bayes over observed note and position features."""

    class_counts: np.ndarray
    position_counts: dict[tuple[str, str], np.ndarray]
    note_counts: dict[str, np.ndarray]
    smoothing: float = 1.0
    minimum_support: int = 5

    @classmethod
    def from_fragrances(
        cls,
        fragrances: pd.DataFrame,
        *,
        smoothing: float = 1.0,
        minimum_support: int = 5,
    ) -> "GenderEvidenceModel":
        required = {"Gender", *NOTE_COLUMNS}
        missing = required - set(fragrances.columns)
        if missing:
            raise ValueError(
                "Fragrance data is missing gender evidence columns: "
                + ", ".join(sorted(missing))
            )

        class_counts = np.zeros(len(GENDERS), dtype=np.float64)
        position_counts: dict[tuple[str, str], np.ndarray] = {}
        note_counts: dict[str, np.ndarray] = {}
        gender_index = {name: index for index, name in enumerate(GENDERS)}

        for _, row in fragrances.iterrows():
            gender = normalize_gender(str(row["Gender"]))
            if gender is None:
                continue
            index = gender_index[gender]
            class_counts[index] += 1.0
            seen_notes: set[str] = set()
            for column in NOTE_COLUMNS:
                position = column.lower()
                seen_position_notes: set[str] = set()
                for raw_note in split_notes(row[column]):
                    note = _normalize_note(raw_note)
                    if not note or note in seen_position_notes:
                        continue
                    seen_position_notes.add(note)
                    key = (position, note)
                    position_counts.setdefault(
                        key, np.zeros(len(GENDERS), dtype=np.float64)
                    )[index] += 1.0
                    seen_notes.add(note)
            for note in seen_notes:
                note_counts.setdefault(
                    note, np.zeros(len(GENDERS), dtype=np.float64)
                )[index] += 1.0

        if not class_counts.all():
            absent = [
                gender
                for gender, count in zip(GENDERS, class_counts, strict=True)
                if count == 0
            ]
            raise ValueError(
                "Fragrance data has no rows for gender classes: "
                + ", ".join(absent)
            )
        return cls(
            class_counts=class_counts,
            position_counts=position_counts,
            note_counts=note_counts,
            smoothing=smoothing,
            minimum_support=minimum_support,
        )

    def assess(self, features: Iterable[tuple[str, str]]) -> GenderAssessment:
        normalized_features = {
            (position.strip().lower(), _normalize_note(note))
            for position, note in features
            if position and note and _normalize_note(note)
        }
        priors = (self.class_counts + self.smoothing) / (
            self.class_counts.sum() + self.smoothing * len(GENDERS)
        )
        log_scores = np.log(priors)
        matched = 0
        evidence_support = 0

        for position, note in sorted(normalized_features):
            counts = self.position_counts.get((position, note))
            if counts is None or counts.sum() < self.minimum_support:
                counts = self.note_counts.get(note)
            if counts is None or counts.sum() < self.minimum_support:
                continue
            likelihood = (counts + self.smoothing) / (
                self.class_counts + 2.0 * self.smoothing
            )
            log_scores += np.log(likelihood)
            matched += 1
            evidence_support += int(counts.sum())

        shifted = log_scores - float(np.max(log_scores))
        probabilities_array = np.exp(shifted)
        probabilities_array /= probabilities_array.sum()
        probabilities = {
            gender: float(probabilities_array[index])
            for index, gender in enumerate(GENDERS)
        }
        predicted = max(GENDERS, key=lambda gender: probabilities[gender])
        return GenderAssessment(
            predicted=predicted,
            probabilities=probabilities,
            evidence_features=matched,
            total_features=len(normalized_features),
            evidence_support=evidence_support,
        )


def gender_conditioned_score(
    objective_score: float,
    assessment: GenderAssessment,
    requested: str | None,
    *,
    gender_weight: float = GENDER_RANKING_WEIGHT,
) -> float:
    """Blend accord objective and requested market-gender fit geometrically."""
    requested = normalize_gender(requested)
    if requested is None:
        return float(objective_score)
    if not 0.0 <= gender_weight <= 1.0:
        raise ValueError("gender_weight must be between zero and one")
    objective = float(np.clip(objective_score, 1e-6, 1.0))
    gender_fit = float(np.clip(assessment.probabilities[requested], 1e-6, 1.0))
    return float(
        np.exp(
            (1.0 - gender_weight) * np.log(objective)
            + gender_weight * np.log(gender_fit)
        )
    )
