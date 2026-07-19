"""Inverse recipe search: target accords -> Top/Middle/Base note pyramids.

Pipeline:
1. Inverse model proposes note probabilities from target accords.
2. Position priors reweight proposals toward notes that belong in each layer.
3. Beam search assembles diverse pyramids.
4. Frozen forward mixture model re-ranks by predicted target-accord score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from odor_prediction.accord_triggers import (
    ACCORD_TRIGGER_PATTERNS,
    ANCHOR_REQUIRED_ACCORDS,
    HybridBreakdown,
    allowed_positions_for_note,
    apply_hybrid_boost,
    aquatic_family_notes,
    family_notes_present,
    note_matches_pattern,
    oud_family_notes,
    trigger_evidence,
)
from odor_prediction.formulation import (
    ACCORD_COLUMNS,
    perfume_molecule_bag,
)
from odor_prediction.gender import (
    GenderAssessment,
    GenderEvidenceModel,
    gender_conditioned_score,
    normalize_gender,
)
from odor_prediction.inverse import InverseArtifact, predict_note_scores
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
        self.canonicalize()

    def canonicalize(self) -> None:
        self.top = sorted(set(self.top))
        self.middle = sorted(set(self.middle))
        self.base = sorted(set(self.base))

    def notes_for(self, position: str) -> list[str]:
        return getattr(self, position)

    def all_notes(self) -> set[str]:
        return set(self.top) | set(self.middle) | set(self.base)

    def note_list(self) -> list[str]:
        return [*self.top, *self.middle, *self.base]

    def signature(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        self.canonicalize()
        return (tuple(self.top), tuple(self.middle), tuple(self.base))


@dataclass
class _Beam:
    pyramid: NotePyramid
    proposal_score: float
    forward_score: float = 0.0
    ranking_score: float = 0.0


class RecipeSearcher:
    """Assemble note pyramids with inverse proposals + forward re-ranking."""

    def __init__(
        self,
        forward_artifact: str | Path = "artifacts/mixture-accords/model.joblib",
        inverse_artifact: str | Path = "artifacts/inverse-notes/model.joblib",
        molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
        fragrance_path: str | Path = "fragrance_dataset.parquet",
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint = joblib.load(forward_artifact)
        self.vocabulary: list[str] = list(self.checkpoint["vocabulary"])
        self.accord_index = {name: i for i, name in enumerate(self.vocabulary)}
        self.thresholds = self.checkpoint.get("thresholds")
        self.max_per_note = int(self.checkpoint.get("max_per_note", 8))
        self.aggregator = self.checkpoint.get("aggregator", "deepsets")

        self.inverse = InverseArtifact.load(inverse_artifact)
        self.inverse_model = self.inverse.build_model().to(self.device)
        self.note_vocabulary = list(self.inverse.note_vocabulary)
        self.priors = self.inverse.position_priors

        self.molecules = pd.read_parquet(molecule_path)
        self.fragrances = pd.read_parquet(fragrance_path).reset_index(drop=True)
        from odor_prediction.formulation import NoteMapper

        self.mapper = NoteMapper.from_molecules(self.molecules)
        self.gender_model = GenderEvidenceModel.from_fragrances(self.fragrances)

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

        proposal_notes = (
            set(self.note_vocabulary)
            | set(oud_family_notes())
            | set(aquatic_family_notes())
        )
        unique_smiles = sorted(
            {
                smi
                for note in proposal_notes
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

        # Frequency for cliché penalty (higher = more common / more generic).
        self.note_frequency = {
            note: float(self.priors.probabilities[index].sum())
            for index, note in enumerate(self.priors.notes)
        }
        # Actually priors are normalized per note; use corpus support via fragrance scan.
        from collections import Counter
        from odor_prediction.formulation import NOTE_COLUMNS, split_notes

        counts: Counter[str] = Counter()
        for column in NOTE_COLUMNS:
            for cell in self.fragrances[column]:
                for note in split_notes(cell):
                    counts[note.lower()] += 1
        total = max(sum(counts.values()), 1)
        self.note_frequency = {
            note: counts.get(note, 0) / total for note in self.note_vocabulary
        }

    def resolve_targets(
        self, accords: list[str]
    ) -> tuple[list[str], dict[str, float]]:
        """Parse ``oud:2, woody`` into names + weights (default weight 1.0)."""
        resolved: list[str] = []
        weights: dict[str, float] = {}
        unknown = []
        for raw in accords:
            token = raw.strip().lower()
            if not token:
                continue
            if ":" in token:
                name, weight_text = token.split(":", 1)
                name = name.strip()
                try:
                    weight = float(weight_text.strip())
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid accord weight in {raw!r}; expected name:number"
                    ) from exc
            else:
                name, weight = token, 1.0
            if name in self.accord_index:
                resolved.append(name)
                weights[name] = weight
                continue
            hits = [value for value in self.vocabulary if name in value or value in name]
            if len(hits) == 1:
                resolved.append(hits[0])
                weights[hits[0]] = weight
            else:
                unknown.append(raw.strip())
        if unknown:
            raise ValueError(
                f"Unknown accords: {unknown}. Available: {', '.join(self.vocabulary)}"
            )
        if not resolved:
            raise ValueError("Provide at least one target accord")
        return resolved, weights

    def score_pyramid(self, pyramid: NotePyramid) -> HybridBreakdown:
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
            chemistry = np.zeros(len(self.vocabulary), dtype=np.float32)
        else:
            stacked = torch.stack(embeddings).to(self.device)
            perfume_index = torch.zeros(
                len(embeddings), dtype=torch.long, device=self.device
            )
            position_tensor = torch.tensor(
                positions, dtype=torch.long, device=self.device
            )
            with torch.no_grad():
                logits = self.model.forward_from_embeddings(
                    stacked, perfume_index, position_tensor
                )
                chemistry = torch.sigmoid(logits).cpu().numpy()[0]
        return apply_hybrid_boost(chemistry, self.vocabulary, pyramid.note_list())

    def target_score(
        self,
        breakdown: HybridBreakdown,
        targets: list[str],
        weights: dict[str, float] | None = None,
        pyramid: NotePyramid | None = None,
    ) -> float:
        """Weighted geometric mean; down-weight name-only and unanchored targets."""
        weights = weights or {name: 1.0 for name in targets}
        values = []
        weight_list = []
        for name in targets:
            index = self.accord_index[name]
            value = float(np.clip(breakdown.final[index], 1e-6, 1.0))
            weight = max(float(weights.get(name, 1.0)), 1e-6)
            source = breakdown.source[index]
            if source == "name-only":
                weight *= 0.5
            if (
                name in ANCHOR_REQUIRED_ACCORDS
                and pyramid is not None
                and not family_notes_present(name, pyramid.note_list())
            ):
                value = min(value, 0.15)
                weight *= 0.35
            values.append(value)
            weight_list.append(weight)
        values_arr = np.asarray(values, dtype=np.float64)
        weight_arr = np.asarray(weight_list, dtype=np.float64)
        weight_arr = weight_arr / weight_arr.sum()
        return float(np.exp(np.sum(weight_arr * np.log(values_arr))))

    def assess_gender(self, pyramid: NotePyramid) -> GenderAssessment:
        return self.gender_model.assess(
            (position, note)
            for position in ("top", "middle", "base")
            for note in pyramid.notes_for(position)
        )

    def exclusion_score(
        self,
        breakdown: HybridBreakdown,
        exclusions: list[str],
        weights: dict[str, float] | None = None,
    ) -> float:
        """Weighted geometric mean probability that excluded accords are absent."""
        if not exclusions:
            return 1.0
        weights = weights or {name: 1.0 for name in exclusions}
        absence = np.asarray(
            [
                np.clip(
                    1.0 - float(breakdown.final[self.accord_index[name]]),
                    1e-6,
                    1.0,
                )
                for name in exclusions
            ],
            dtype=np.float64,
        )
        weight_arr = np.asarray(
            [max(float(weights.get(name, 1.0)), 1e-6) for name in exclusions],
            dtype=np.float64,
        )
        weight_arr = weight_arr / weight_arr.sum()
        return float(np.exp(np.sum(weight_arr * np.log(absence))))

    def objective_score(
        self,
        breakdown: HybridBreakdown,
        targets: list[str],
        weights: dict[str, float],
        exclusions: list[str],
        exclusion_weights: dict[str, float],
        pyramid: NotePyramid,
    ) -> float:
        """Reward target accords and penalize predicted excluded accords."""
        target = self.target_score(breakdown, targets, weights, pyramid=pyramid)
        return target * self.exclusion_score(
            breakdown, exclusions, exclusion_weights
        )

    def rank_accords(
        self, breakdown: HybridBreakdown, top_k: int = 8
    ) -> list[dict[str, Any]]:
        ranked = sorted(
            (
                {
                    "accord": name,
                    "probability": float(breakdown.final[index]),
                    "chemistry_probability": float(breakdown.chemistry[index]),
                    "name_boost": float(breakdown.name_boost[index]),
                    "source": breakdown.source[index],
                    "above_threshold": bool(
                        self.thresholds is not None
                        and breakdown.final[index] >= float(self.thresholds[index])
                    ),
                }
                for index, name in enumerate(self.vocabulary)
            ),
            key=lambda item: -item["probability"],
        )
        return ranked[:top_k]

    def target_breakdown(
        self, breakdown: HybridBreakdown, targets: list[str]
    ) -> dict[str, dict[str, Any]]:
        rows = {}
        for name in targets:
            index = self.accord_index[name]
            rows[name] = {
                "final": float(breakdown.final[index]),
                "chemistry": float(breakdown.chemistry[index]),
                "name_boost": float(breakdown.name_boost[index]),
                "source": breakdown.source[index],
            }
        return rows

    def proposal_scores(self, targets: list[str]) -> dict[str, dict[str, float]]:
        """Inverse model probs × position prior, with hard position constraints."""
        inverse_probs = predict_note_scores(
            self.inverse, targets, model=self.inverse_model, device=self.device
        )
        proposals: dict[str, dict[str, float]] = {
            "top": {},
            "middle": {},
            "base": {},
        }
        for position in ("top", "middle", "base"):
            for index, note in enumerate(self.note_vocabulary):
                if position not in allowed_positions_for_note(note):
                    continue
                prior = self.priors.prior(note, position)
                score = float(inverse_probs[position][index]) * (prior**0.5)
                freq = self.note_frequency.get(note, 0.0)
                score *= 1.0 / (1.0 + 8.0 * freq)
                proposals[position][note] = score

        if "oud" in targets:
            for note in oud_family_notes():
                for position in allowed_positions_for_note(note):
                    prior = (
                        self.priors.prior(note, position)
                        if note in self.priors.notes
                        else {"top": 0.05, "middle": 0.25, "base": 0.70}[position]
                    )
                    proposals[position][note] = max(
                        proposals[position].get(note, 0.0),
                        0.45 * (prior**0.5),
                    )
        if any(name in targets for name in ("aquatic", "ozonic", "marine")):
            for note in aquatic_family_notes():
                for position in allowed_positions_for_note(note):
                    prior = (
                        self.priors.prior(note, position)
                        if note in self.priors.notes
                        else {"top": 0.45, "middle": 0.35, "base": 0.20}[position]
                    )
                    proposals[position][note] = max(
                        proposals[position].get(note, 0.0),
                        0.50 * (prior**0.5),
                    )
        return proposals

    def beam_search(
        self,
        targets: list[str],
        weights: dict[str, float] | None = None,
        exclusions: list[str] | None = None,
        exclusion_weights: dict[str, float] | None = None,
        gender: str | None = None,
        max_top: int = 3,
        max_middle: int = 3,
        max_base: int = 3,
        beam_width: int = 12,
        n_results: int = 5,
        proposal_pool: int = 40,
        novelty_penalty: float = 0.45,
    ) -> list[dict[str, Any]]:
        gender = normalize_gender(gender)
        weights = weights or {name: 1.0 for name in targets}
        exclusions = exclusions or []
        exclusion_weights = exclusion_weights or {
            name: 1.0 for name in exclusions
        }
        proposals = self.proposal_scores(targets)
        for target in targets:
            boost = 0.35 * float(weights.get(target, 1.0))
            for position in ("top", "middle", "base"):
                if target in proposals[position]:
                    proposals[position][target] += boost
                for note in list(proposals[position]):
                    if target in note or note in target:
                        proposals[position][note] += 0.15 * float(
                            weights.get(target, 1.0)
                        )
                    evidence = trigger_evidence([note])
                    if target in evidence:
                        proposals[position][note] += (
                            0.25 * evidence[target] * float(weights.get(target, 1.0))
                        )

        # Large candidate pool, then sequential novelty selection.
        # After each pick, re-expand a mini-beam with banned base notes zeroed
        # so alternatives (vetiver/benzoin/etc.) enter the pool.
        selected: list[_Beam] = []
        used_notes: set[str] = set()
        used_base: set[str] = set()
        remaining = self._expand_beam_pool(
            proposals=proposals,
            targets=targets,
            weights=weights,
            exclusions=exclusions,
            exclusion_weights=exclusion_weights,
            gender=gender,
            max_top=max_top,
            max_middle=max_middle,
            max_base=max_base,
            beam_width=max(beam_width, n_results * 4),
            proposal_pool=proposal_pool,
            keep=max(beam_width * 6, n_results * 12),
        )
        lambda_base = float(novelty_penalty)
        lambda_all = float(novelty_penalty) * 0.55
        seen_signatures = {beam.pyramid.signature() for beam in remaining}

        while remaining and len(selected) < n_results:
            best_index = None
            best_value = -1e9
            for index, beam in enumerate(remaining):
                notes = set(beam.pyramid.note_list())
                base = set(beam.pyramid.base)
                base_overlap = len(base & used_base) / max(len(base), 1)
                note_overlap = len(notes & used_notes) / max(len(notes), 1)
                # Hard-avoid repeating base notes when alternatives exist.
                if used_base and base and base.issubset(used_base):
                    continue
                value = (
                    beam.ranking_score
                    - lambda_base * base_overlap
                    - lambda_all * note_overlap
                )
                if value > best_value:
                    best_value = value
                    best_index = index
            if best_index is None:
                best_index = 0
            chosen = remaining.pop(best_index)
            selected.append(chosen)
            used_notes.update(chosen.pyramid.note_list())
            used_base.update(chosen.pyramid.base)

            if len(selected) >= n_results:
                break
            # Force fresh proposals away from already-used base notes.
            banned_proposals = {
                position: dict(scores) for position, scores in proposals.items()
            }
            for note in used_base:
                if note in banned_proposals["base"]:
                    banned_proposals["base"][note] = 0.0
                for position in ("top", "middle"):
                    if note in banned_proposals[position]:
                        banned_proposals[position][note] *= 0.15
            fresh = self._expand_beam_pool(
                proposals=banned_proposals,
                targets=targets,
                weights=weights,
                exclusions=exclusions,
                exclusion_weights=exclusion_weights,
                gender=gender,
                max_top=max_top,
                max_middle=max_middle,
                max_base=max_base,
                beam_width=max(beam_width, n_results * 3),
                proposal_pool=proposal_pool,
                keep=max(beam_width * 4, n_results * 8),
            )
            for beam in fresh:
                signature = beam.pyramid.signature()
                if signature in seen_signatures:
                    continue
                seen_signatures.add(signature)
                remaining.append(beam)

        results = []
        for rank, beam in enumerate(selected, start=1):
            breakdown = self.score_pyramid(beam.pyramid)
            target_score = self.target_score(
                breakdown, targets, weights, pyramid=beam.pyramid
            )
            exclusion_score = self.exclusion_score(
                breakdown, exclusions, exclusion_weights
            )
            gender_assessment = self.assess_gender(beam.pyramid)
            objective_score = target_score * exclusion_score
            results.append(
                {
                    "rank": rank,
                    "method": "inverse_beam_forward_rerank_hybrid",
                    "targets": targets,
                    "weights": weights,
                    "exclusions": exclusions,
                    "exclusion_weights": exclusion_weights,
                    "target_score": target_score,
                    "exclusion_score": exclusion_score,
                    "objective_score": objective_score,
                    "ranking_score": gender_conditioned_score(
                        objective_score, gender_assessment, gender
                    ),
                    "gender": gender_assessment.as_dict(requested=gender),
                    "proposal_score": beam.proposal_score,
                    "trigger_evidence": trigger_evidence(beam.pyramid.note_list()),
                    "recipe": {
                        "top": beam.pyramid.top,
                        "middle": beam.pyramid.middle,
                        "base": beam.pyramid.base,
                    },
                    "predicted_accords": self.rank_accords(breakdown),
                    "target_probabilities": self.target_breakdown(breakdown, targets),
                    "excluded_probabilities": self.target_breakdown(
                        breakdown, exclusions
                    ),
                }
            )
        return results

    def _expand_beam_pool(
        self,
        proposals: dict[str, dict[str, float]],
        targets: list[str],
        weights: dict[str, float],
        exclusions: list[str],
        exclusion_weights: dict[str, float],
        gender: str | None,
        max_top: int,
        max_middle: int,
        max_base: int,
        beam_width: int,
        proposal_pool: int,
        keep: int,
    ) -> list[_Beam]:
        pools = {
            position: [
                note
                for note, _score in sorted(
                    proposals[position].items(), key=lambda item: -item[1]
                )[:proposal_pool]
                if position in allowed_positions_for_note(note)
            ]
            for position in ("top", "middle", "base")
        }
        beams = [_Beam(NotePyramid(), 0.0)]
        schedule = (
            [("top", max_top)] + [("middle", max_middle)] + [("base", max_base)]
        )
        for position, limit in schedule:
            for _slot in range(limit):
                expanded: list[_Beam] = []
                seen_signatures: set[
                    tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
                ] = set()
                for beam in beams:
                    used = beam.pyramid.all_notes()
                    for note in pools[position]:
                        if note in used:
                            continue
                        if position not in allowed_positions_for_note(note):
                            continue
                        family_penalty = _family_stack_penalty(beam.pyramid, note)
                        if family_penalty >= 0.99:
                            continue
                        trial = beam.pyramid.copy()
                        trial.add(position, note)
                        signature = trial.signature()
                        if signature in seen_signatures:
                            continue
                        seen_signatures.add(signature)
                        proposal = (
                            beam.proposal_score
                            + proposals[position][note] * (1.0 - family_penalty)
                        )
                        expanded.append(_Beam(trial, proposal))
                    if beam.pyramid.notes_for(position):
                        signature = beam.pyramid.signature()
                        if signature not in seen_signatures:
                            seen_signatures.add(signature)
                            expanded.append(beam)
                if not expanded:
                    break
                expanded.sort(key=lambda item: -item.proposal_score)
                beams = expanded[: max(beam_width * 4, keep)]
                for beam in beams:
                    breakdown = self.score_pyramid(beam.pyramid)
                    beam.forward_score = self.objective_score(
                        breakdown,
                        targets,
                        weights,
                        exclusions,
                        exclusion_weights,
                        beam.pyramid,
                    )
                    beam.ranking_score = gender_conditioned_score(
                        beam.forward_score,
                        self.assess_gender(beam.pyramid),
                        gender,
                    )
                proposal_scores = [beam.proposal_score for beam in beams]
                low = min(proposal_scores) if proposal_scores else 0.0
                high = max(proposal_scores) if proposal_scores else 1.0
                span = high - low if high > low else 1.0

                def _rank_key(item: _Beam) -> float:
                    normalized = (item.proposal_score - low) / span
                    return -(0.8 * item.ranking_score + 0.2 * normalized)

                beams.sort(key=_rank_key)
                beams = beams[:beam_width]
        # Keep a wider scored pool for novelty selection.
        beams.sort(key=lambda item: -item.ranking_score)
        return beams[:keep]

    def retrieve_references(
        self,
        targets: list[str],
        exclusions: list[str] | None = None,
        gender: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        gender = normalize_gender(gender)
        target_set = set(targets)
        exclusion_set = set(exclusions or [])
        records: list[dict[str, Any]] = []
        for _, row in self.fragrances.iterrows():
            row_gender = str(row.get("Gender", "")).strip().lower()
            if gender is not None and row_gender != gender:
                continue
            listed = []
            for column in ACCORD_COLUMNS:
                value = row[column]
                if (
                    isinstance(value, str)
                    and value.strip()
                    and value.strip().lower() != "nan"
                ):
                    listed.append(value.strip().lower())
            listed_set = set(listed)
            if listed_set & exclusion_set:
                continue
            hit = listed_set & target_set
            if not hit:
                continue
            try:
                rating_value = float(str(row.get("Rating Value")).replace(",", "."))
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
                    "gender": row_gender,
                    "accords": listed,
                    "matched_targets": sorted(hit),
                    "recall": len(hit) / len(target_set),
                    "precision": len(hit) / max(len(listed_set), 1),
                    "rating": rating_value,
                    "rating_count": rating_count,
                    "top": row.get("Top") if isinstance(row.get("Top"), str) else "",
                    "middle": (
                        row.get("Middle") if isinstance(row.get("Middle"), str) else ""
                    ),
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


def _jaccard(left: list[str], right: list[str]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _family_stack_penalty(pyramid: NotePyramid, note: str) -> float:
    """Penalize / block adding another note from an already-represented family."""
    existing = pyramid.note_list()
    for _accord, patterns in ACCORD_TRIGGER_PATTERNS.items():
        note_in_family = any(note_matches_pattern(note, pattern) for pattern in patterns)
        if not note_in_family:
            continue
        count = sum(
            1
            for existing_note in existing
            if any(
                note_matches_pattern(existing_note, pattern) for pattern in patterns
            )
        )
        if count >= 2:
            return 0.99
        if count == 1:
            return 0.55
    return 0.0


def search_recipes(
    accords: list[str] | str,
    exclude_accords: list[str] | str | None = None,
    forward_artifact: str | Path = "artifacts/mixture-accords/model.joblib",
    inverse_artifact: str | Path = "artifacts/inverse-notes/model.joblib",
    molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
    fragrance_path: str | Path = "fragrance_dataset.parquet",
    max_top: int = 3,
    max_middle: int = 3,
    max_base: int = 3,
    references: int = 5,
    n_recipes: int = 5,
    beam_width: int = 12,
    top_k_accords: int = 8,
    novelty_penalty: float = 0.45,
    gender: str | None = None,
) -> dict[str, Any]:
    gender = normalize_gender(gender)
    if isinstance(accords, str):
        accords = [part.strip() for part in accords.split(",") if part.strip()]
    searcher = RecipeSearcher(
        forward_artifact=forward_artifact,
        inverse_artifact=inverse_artifact,
        molecule_path=molecule_path,
        fragrance_path=fragrance_path,
    )
    targets, weights = searcher.resolve_targets(accords)
    if isinstance(exclude_accords, str):
        exclude_accords = [
            part.strip() for part in exclude_accords.split(",") if part.strip()
        ]
    exclusions, exclusion_weights = (
        searcher.resolve_targets(exclude_accords)
        if exclude_accords
        else ([], {})
    )
    overlap = sorted(set(targets) & set(exclusions))
    if overlap:
        raise ValueError(
            "Accords cannot be both targeted and excluded: " + ", ".join(overlap)
        )
    suggestions = searcher.beam_search(
        targets,
        weights=weights,
        exclusions=exclusions,
        exclusion_weights=exclusion_weights,
        gender=gender,
        max_top=max_top,
        max_middle=max_middle,
        max_base=max_base,
        beam_width=beam_width,
        n_results=n_recipes,
        novelty_penalty=novelty_penalty,
    )
    for suggestion in suggestions:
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
        "weights": weights,
        "exclusions": exclusions,
        "exclusion_weights": exclusion_weights,
        "requested_gender": gender,
        "suggestions": suggestions,
        "suggestion": suggestions[0] if suggestions else {},
        "references": searcher.retrieve_references(
            targets, exclusions=exclusions, gender=gender, limit=references
        ),
        "available_accords": searcher.vocabulary,
    }


def audit_accord_chemistry(
    accords: list[str] | str,
    fragrance_path: str | Path = "fragrance_dataset.parquet",
    molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
    forward_artifact: str | Path = "artifacts/mixture-accords/model.joblib",
    sample_per_accord: int = 40,
    output_path: str | Path = "artifacts/accord_chemistry_audit.json",
) -> dict[str, Any]:
    """Estimate mean chemistry score for Fragrantica rows tagged with each accord."""
    import json
    from odor_prediction.formulation import NoteMapper, load_frames
    from odor_prediction.mixture_training import (
        load_pretrained_encoder,
        precompute_embeddings,
    )

    if isinstance(accords, str):
        accords = [part.strip() for part in accords.split(",") if part.strip()]
    # strip weights if present
    accords = [a.split(":")[0].strip().lower() for a in accords if a.strip()]

    molecules, fragrances = load_frames(molecule_path, fragrance_path)
    fragrances = fragrances.reset_index(drop=True)
    mapper = NoteMapper.from_molecules(molecules)
    checkpoint = joblib.load(forward_artifact)
    vocabulary = list(checkpoint["vocabulary"])
    encoder, mean, scale = load_pretrained_encoder(checkpoint["encoder_artifact"])
    model = MixtureAccordModel(
        encoder=encoder,
        num_accords=len(vocabulary),
        aggregator=checkpoint.get("aggregator", "deepsets"),
        freeze_encoder=True,
        projection_dim=int(checkpoint.get("projection_dim", 256)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    report: dict[str, Any] = {"accords": {}, "tobacco_regime": []}
    for accord in accords:
        if accord not in vocabulary:
            report["accords"][accord] = {"error": "not in vocabulary"}
            continue
        rows = []
        for _, row in fragrances.iterrows():
            listed = [
                str(row[c]).strip().lower()
                for c in ACCORD_COLUMNS
                if isinstance(row[c], str) and str(row[c]).strip().lower() not in ("", "nan")
            ]
            if accord in listed:
                rows.append(row)
            if len(rows) >= sample_per_accord:
                break
        chem_scores = []
        for row in rows:
            bag = perfume_molecule_bag(row, mapper, max_per_note=8)
            smiles = []
            seen = set()
            for _pos, _note, smi in bag:
                if smi not in seen:
                    seen.add(smi)
                    smiles.append(smi)
            if not smiles:
                chem_scores.append(0.0)
                continue
            emb = precompute_embeddings(smiles, encoder, mean, scale)
            stacked = torch.stack([emb[s] for s in smiles])
            pidx = torch.zeros(len(smiles), dtype=torch.long)
            # positions unused for chemistry-only; use zeros
            pos = torch.zeros(len(smiles), dtype=torch.long)
            with torch.no_grad():
                logits = model.forward_from_embeddings(stacked, pidx, pos)
                probs = torch.sigmoid(logits).numpy()[0]
            chem_scores.append(float(probs[vocabulary.index(accord)]))
        mean_chem = float(np.mean(chem_scores)) if chem_scores else float("nan")
        report["accords"][accord] = {
            "n_samples": len(chem_scores),
            "mean_chemistry": mean_chem,
            "median_chemistry": float(np.median(chem_scores)) if chem_scores else float("nan"),
            "tobacco_regime": bool(mean_chem < 0.05) if chem_scores else True,
        }
        if report["accords"][accord]["tobacco_regime"]:
            report["tobacco_regime"].append(accord)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
