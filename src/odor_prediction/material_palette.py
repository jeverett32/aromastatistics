"""Concrete-material palette search with model sensitivity comparisons.

This module deliberately recommends presence/absence palettes, not formulas.
Catalog entries are represented by weak note-to-molecule proxies; no quantity,
safety, regulatory, or verified ingredient claims are made.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import torch

from odor_prediction.accord_triggers import HybridBreakdown, apply_hybrid_boost
from odor_prediction.formulation import NoteMapper
from odor_prediction.gender import (
    GenderAssessment,
    GenderEvidenceModel,
    gender_conditioned_score,
    normalize_gender,
)
from odor_prediction.material_catalog import (
    Material,
    MaterialCatalog,
    load_material_catalog,
    validate_catalog_model_support,
)
from odor_prediction.mixture import POSITION_INDEX, MixtureAccordModel
from odor_prediction.mixture_training import (
    load_pretrained_encoder,
    precompute_embeddings,
)

LIMITATIONS = (
    "Materials are represented by weak note-to-molecule candidate proxies, "
    "not verified ingredient structures.",
    "Scores compare material presence or absence; they do not model amount, "
    "concentration, evaporation, or physical interactions.",
    "Curated substitutions are alternatives to test, not drop-in equivalents.",
    "Predicted trade-offs are accord-score changes, not safety or regulatory effects.",
    "Gender output estimates Fragrantica market classification from note-position "
    "associations; it is not an intrinsic property of a smell.",
)


@dataclass(frozen=True, order=True)
class PaletteItem:
    material_id: str
    position: str


@dataclass
class _PaletteBeam:
    items: tuple[PaletteItem, ...]
    objective_score: float
    ranking_score: float = 0.0


def resolve_accords(
    accords: list[str] | str,
    vocabulary: list[str] | tuple[str, ...],
    *,
    required: bool = True,
) -> tuple[list[str], dict[str, float]]:
    """Resolve comma-separated accord names and optional positive weights."""
    if isinstance(accords, str):
        accords = [part.strip() for part in accords.split(",") if part.strip()]
    index = set(vocabulary)
    resolved: list[str] = []
    weights: dict[str, float] = {}
    unknown: list[str] = []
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
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError(f"Accord weight must be positive in {raw!r}")
        if name not in index:
            hits = [value for value in vocabulary if name in value or value in name]
            if len(hits) == 1:
                name = hits[0]
            else:
                unknown.append(raw.strip())
                continue
        if name not in resolved:
            resolved.append(name)
        weights[name] = weight
    if unknown:
        raise ValueError(
            f"Unknown accords: {unknown}. Available: {', '.join(vocabulary)}"
        )
    if required and not resolved:
        raise ValueError("Provide at least one target accord")
    return resolved, weights


def chemistry_objective(
    probabilities: np.ndarray,
    accord_index: dict[str, int],
    targets: list[str],
    weights: dict[str, float],
    exclusions: list[str],
    exclusion_weights: dict[str, float],
) -> tuple[float, float, float]:
    """Return target, predicted-absence, and combined chemistry scores."""

    def weighted_geometric(values: Iterable[float], names: list[str], w: dict[str, float]) -> float:
        array = np.clip(np.asarray(list(values), dtype=np.float64), 1e-6, 1.0)
        weight_array = np.asarray([w[name] for name in names], dtype=np.float64)
        weight_array /= weight_array.sum()
        return float(np.exp(np.sum(weight_array * np.log(array))))

    target_score = weighted_geometric(
        (float(probabilities[accord_index[name]]) for name in targets),
        targets,
        weights,
    )
    exclusion_score = (
        weighted_geometric(
            (
                1.0 - float(probabilities[accord_index[name]])
                for name in exclusions
            ),
            exclusions,
            exclusion_weights,
        )
        if exclusions
        else 1.0
    )
    return target_score, exclusion_score, target_score * exclusion_score


def probability_deltas(
    baseline: np.ndarray,
    comparison: np.ndarray,
    vocabulary: list[str] | tuple[str, ...],
) -> dict[str, float]:
    """Return comparison-minus-baseline deltas in vocabulary order."""
    return {
        name: float(comparison[index] - baseline[index])
        for index, name in enumerate(vocabulary)
    }


class MaterialPaletteAssistant:
    """Search concrete catalog palettes and explain model sensitivity."""

    def __init__(
        self,
        forward_artifact: str | Path = "artifacts/mixture-accords/model.joblib",
        molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
        fragrance_path: str | Path = "fragrance_dataset.parquet",
        catalog_path: str | Path | None = None,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.forward_artifact = str(forward_artifact)
        self.catalog: MaterialCatalog = load_material_catalog(catalog_path)
        self.checkpoint = joblib.load(forward_artifact)
        self.vocabulary: list[str] = list(self.checkpoint["vocabulary"])
        self.accord_index = {name: index for index, name in enumerate(self.vocabulary)}
        self.max_per_note = int(self.checkpoint.get("max_per_note", 8))

        molecules = pd.read_parquet(molecule_path)
        fragrances = pd.read_parquet(fragrance_path)
        self.mapper = NoteMapper.from_molecules(molecules)
        self.gender_model = GenderEvidenceModel.from_fragrances(fragrances)
        validate_catalog_model_support(self.catalog, self.mapper, self.vocabulary)

        encoder, descriptor_mean, descriptor_scale = load_pretrained_encoder(
            self.checkpoint["encoder_artifact"], device=self.device
        )
        self.model = MixtureAccordModel(
            encoder=encoder,
            num_accords=len(self.vocabulary),
            aggregator=self.checkpoint.get("aggregator", "deepsets"),
            freeze_encoder=True,
            projection_dim=int(self.checkpoint.get("projection_dim", 256)),
        )
        self.model.load_state_dict(self.checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        unique_smiles = sorted(
            {
                smiles
                for material in self.catalog.materials
                for smiles in self.mapper.note_to_smiles(
                    material.model_note, max_per_note=self.max_per_note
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

    def score_palette(self, items: Iterable[PaletteItem]) -> HybridBreakdown:
        """Score one palette, preserving raw chemistry and lexical evidence."""
        ordered = tuple(sorted(items))
        seen: set[str] = set()
        embeddings: list[torch.Tensor] = []
        positions: list[int] = []
        notes: list[str] = []
        for item in ordered:
            material = self.catalog.by_id.get(item.material_id)
            if material is None:
                raise ValueError(f"Unknown catalog material: {item.material_id}")
            if item.position not in material.positions:
                raise ValueError(
                    f"{material.name} is not allowed in position {item.position}"
                )
            notes.append(material.model_note)
            for smiles in self.mapper.note_to_smiles(
                material.model_note, max_per_note=self.max_per_note
            ):
                if smiles in seen or smiles not in self.embedding_table:
                    continue
                seen.add(smiles)
                embeddings.append(self.embedding_table[smiles])
                positions.append(POSITION_INDEX[item.position])
        if not embeddings:
            raise ValueError("Palette has no model-supported molecular proxies")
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
        return apply_hybrid_boost(chemistry, self.vocabulary, notes)

    def _candidate_materials(
        self,
        targets: list[str],
        weights: dict[str, float],
        exclusions: list[str],
        exclusion_weights: dict[str, float],
        limit: int,
    ) -> list[Material]:
        def relevance(material: Material) -> tuple[float, str]:
            reward = sum(
                weights[target] for target in targets if target in material.effect_tags
            )
            risk = sum(
                exclusion_weights[name]
                for name in exclusions
                if name in material.effect_tags or name in material.tradeoff_tags
            )
            role_bonus = 0.08 * len(set(material.roles) & {"bridge", "diffuser", "fixative"})
            return reward - risk + role_bonus, material.id

        ranked = sorted(
            self.catalog.materials,
            key=lambda material: (-relevance(material)[0], relevance(material)[1]),
        )
        return ranked[: max(limit, 1)]

    def assess_gender(self, items: Iterable[PaletteItem]) -> GenderAssessment:
        return self.gender_model.assess(
            (
                item.position,
                self.catalog.by_id[item.material_id].model_note,
            )
            for item in items
        )

    def _objective(
        self,
        items: tuple[PaletteItem, ...],
        targets: list[str],
        weights: dict[str, float],
        exclusions: list[str],
        exclusion_weights: dict[str, float],
    ) -> float:
        breakdown = self.score_palette(items)
        _target, _absence, objective = chemistry_objective(
            breakdown.chemistry,
            self.accord_index,
            targets,
            weights,
            exclusions,
            exclusion_weights,
        )
        return objective

    def _search_beams(
        self,
        candidates: list[Material],
        targets: list[str],
        weights: dict[str, float],
        exclusions: list[str],
        exclusion_weights: dict[str, float],
        gender: str | None,
        palette_size: int,
        beam_width: int,
    ) -> list[_PaletteBeam]:
        beams = [_PaletteBeam((), 0.0, 0.0)]
        for _slot in range(palette_size):
            expanded: dict[tuple[PaletteItem, ...], _PaletteBeam] = {}
            for beam in beams:
                used = {item.material_id for item in beam.items}
                for material in candidates:
                    if material.id in used:
                        continue
                    for position in material.positions:
                        items = tuple(
                            sorted((*beam.items, PaletteItem(material.id, position)))
                        )
                        objective = self._objective(
                            items,
                            targets,
                            weights,
                            exclusions,
                            exclusion_weights,
                        )
                        assessment = self.assess_gender(items)
                        expanded[items] = _PaletteBeam(
                            items,
                            objective,
                            gender_conditioned_score(objective, assessment, gender),
                        )
            beams = sorted(
                expanded.values(),
                key=lambda beam: (-beam.ranking_score, beam.items),
            )[:beam_width]
            if not beams:
                break
        if palette_size >= 3:
            covered = [
                beam
                for beam in beams
                if {item.position for item in beam.items}
                == {"top", "middle", "base"}
            ]
            if covered:
                beams = covered
        return sorted(
            beams, key=lambda beam: (-beam.ranking_score, beam.items)
        )

    def _rank_profile(
        self, breakdown: HybridBreakdown, top_k: int
    ) -> list[dict[str, Any]]:
        rows = [
            {
                "accord": name,
                "chemistry_probability": float(breakdown.chemistry[index]),
                "final_probability": float(breakdown.final[index]),
                "name_boost": float(breakdown.name_boost[index]),
                "source": breakdown.source[index],
            }
            for index, name in enumerate(self.vocabulary)
        ]
        rows.sort(key=lambda row: (-row["chemistry_probability"], row["accord"]))
        return rows[:top_k]

    def _selected_deltas(
        self,
        baseline: HybridBreakdown,
        comparison: HybridBreakdown,
        targets: list[str],
        exclusions: list[str],
    ) -> dict[str, Any]:
        chemistry = probability_deltas(
            baseline.chemistry, comparison.chemistry, self.vocabulary
        )
        final = probability_deltas(
            baseline.final, comparison.final, self.vocabulary
        )
        non_targets = [
            name
            for name in self.vocabulary
            if name not in set(targets) | set(exclusions)
        ]
        tradeoffs = sorted(
            (
                {"accord": name, "chemistry_delta": chemistry[name]}
                for name in non_targets
            ),
            key=lambda row: (-abs(row["chemistry_delta"]), row["accord"]),
        )[:3]
        return {
            "target_chemistry_deltas": {
                name: chemistry[name] for name in targets
            },
            "excluded_chemistry_deltas": {
                name: chemistry[name] for name in exclusions
            },
            "target_final_deltas": {name: final[name] for name in targets},
            "largest_off_target_deltas": tradeoffs,
        }

    def _describe_palette(
        self,
        beam: _PaletteBeam,
        candidates: list[Material],
        targets: list[str],
        weights: dict[str, float],
        exclusions: list[str],
        exclusion_weights: dict[str, float],
        top_k: int,
        add_comparisons: int,
        gender: str | None = None,
    ) -> dict[str, Any]:
        baseline = self.score_palette(beam.items)
        target_score, exclusion_score, objective = chemistry_objective(
            baseline.chemistry,
            self.accord_index,
            targets,
            weights,
            exclusions,
            exclusion_weights,
        )
        catalog_by_id = self.catalog.by_id
        materials = []
        removals = []
        substitutions = []
        for item in beam.items:
            material = catalog_by_id[item.material_id]
            material_row: dict[str, Any] = {
                "id": material.id,
                "name": material.name,
                "kind": material.kind,
                "position": item.position,
                "roles": list(material.roles),
                "curated_expected_effects": list(material.effect_tags),
                "curated_tradeoffs": list(material.tradeoff_tags),
                "curated_substitution_ids": list(material.substitution_ids),
                "provenance": material.provenance,
            }
            reduced = tuple(value for value in beam.items if value != item)
            if reduced:
                reduced_score = self.score_palette(reduced)
                removal = self._selected_deltas(
                    baseline, reduced_score, targets, exclusions
                )
                material_row["predicted_target_contributions"] = {
                    name: -delta
                    for name, delta in removal[
                        "target_chemistry_deltas"
                    ].items()
                }
                material_row["predicted_off_target_contributions"] = [
                    {
                        "accord": row["accord"],
                        "chemistry_delta": -row["chemistry_delta"],
                    }
                    for row in removal["largest_off_target_deltas"]
                ]
                removals.append(
                    {
                        "material_id": material.id,
                        "material_name": material.name,
                        "interpretation": "without_minus_baseline",
                        **removal,
                    }
                )
            materials.append(material_row)
            for substitute_id in material.substitution_ids[:2]:
                substitute = catalog_by_id[substitute_id]
                allowed_position = (
                    item.position
                    if item.position in substitute.positions
                    else substitute.positions[0]
                )
                replaced = tuple(
                    sorted(
                        (
                            PaletteItem(substitute.id, allowed_position)
                            if value == item
                            else value
                        )
                        for value in beam.items
                    )
                )
                if len({value.material_id for value in replaced}) != len(replaced):
                    continue
                replaced_score = self.score_palette(replaced)
                substitutions.append(
                    {
                        "material_id": material.id,
                        "substitute_id": substitute.id,
                        "substitute_name": substitute.name,
                        "position": allowed_position,
                        "interpretation": "substitution_minus_baseline",
                        **self._selected_deltas(
                            baseline, replaced_score, targets, exclusions
                        ),
                    }
                )

        used = {item.material_id for item in beam.items}
        additions = []
        for material in candidates:
            if material.id in used:
                continue
            best: tuple[float, str, HybridBreakdown] | None = None
            for position in material.positions:
                added_items = tuple(
                    sorted((*beam.items, PaletteItem(material.id, position)))
                )
                added_score = self.score_palette(added_items)
                *_parts, added_objective = chemistry_objective(
                    added_score.chemistry,
                    self.accord_index,
                    targets,
                    weights,
                    exclusions,
                    exclusion_weights,
                )
                choice = (added_objective, position, added_score)
                if best is None or choice[0] > best[0]:
                    best = choice
            if best is not None:
                additions.append(
                    {
                        "material_id": material.id,
                        "material_name": material.name,
                        "position": best[1],
                        "objective_delta": best[0] - objective,
                        "interpretation": "with_addition_minus_baseline",
                        **self._selected_deltas(
                            baseline, best[2], targets, exclusions
                        ),
                    }
                )
        additions.sort(
            key=lambda row: (-row["objective_delta"], row["material_id"])
        )
        gender_assessment = self.assess_gender(beam.items)
        return {
            "objective_score": objective,
            "ranking_score": gender_conditioned_score(
                objective, gender_assessment, gender
            ),
            "gender": gender_assessment.as_dict(requested=gender),
            "target_score": target_score,
            "excluded_absence_score": exclusion_score,
            "materials": materials,
            "predicted_accords": self._rank_profile(baseline, top_k),
            "comparisons": {
                "remove": removals,
                "add": additions[:add_comparisons],
                "substitute": substitutions,
            },
        }

    def recommend(
        self,
        accords: list[str] | str,
        exclude_accords: list[str] | str = (),
        palette_size: int = 6,
        n_palettes: int = 3,
        beam_width: int = 16,
        candidate_limit: int = 18,
        top_k: int = 8,
        add_comparisons: int = 3,
        gender: str | None = None,
    ) -> dict[str, Any]:
        gender = normalize_gender(gender)
        if palette_size < 2:
            raise ValueError("palette_size must be at least 2")
        if n_palettes < 1:
            raise ValueError("n_palettes must be at least 1")
        targets, weights = resolve_accords(accords, self.vocabulary)
        exclusions, exclusion_weights = resolve_accords(
            exclude_accords, self.vocabulary, required=False
        )
        overlap = sorted(set(targets) & set(exclusions))
        if overlap:
            raise ValueError(
                "Accords cannot be both targeted and excluded: "
                + ", ".join(overlap)
            )
        candidates = self._candidate_materials(
            targets,
            weights,
            exclusions,
            exclusion_weights,
            limit=max(candidate_limit, palette_size),
        )
        beams = self._search_beams(
            candidates,
            targets,
            weights,
            exclusions,
            exclusion_weights,
            gender,
            palette_size,
            max(beam_width, n_palettes),
        )
        selected: list[_PaletteBeam] = []
        remaining = list(beams)
        while remaining and len(selected) < n_palettes:
            best = max(
                remaining,
                key=lambda beam: (
                    beam.ranking_score
                    - 0.12
                    * max(
                        (
                            len(
                                {item.material_id for item in beam.items}
                                & {item.material_id for item in prior.items}
                            )
                            / palette_size
                            for prior in selected
                        ),
                        default=0.0,
                    ),
                    tuple(reversed(beam.items)),
                ),
            )
            selected.append(best)
            remaining.remove(best)
        palettes = [
            {
                "rank": rank,
                **self._describe_palette(
                    beam,
                    candidates,
                    targets,
                    weights,
                    exclusions,
                    exclusion_weights,
                    top_k,
                    add_comparisons,
                    gender,
                ),
            }
            for rank, beam in enumerate(selected, start=1)
        ]
        return {
            "schema_version": 1,
            "catalog_version": self.catalog.version,
            "prediction_basis": self.catalog.prediction_basis,
            "model_artifact": self.forward_artifact,
            "targets": targets,
            "weights": weights,
            "exclusions": exclusions,
            "exclusion_weights": exclusion_weights,
            "requested_gender": gender,
            "palettes": palettes,
            "limitations": list(LIMITATIONS),
        }


def recommend_material_palettes(
    accords: list[str] | str,
    exclude_accords: list[str] | str = (),
    forward_artifact: str | Path = "artifacts/mixture-accords/model.joblib",
    molecule_path: str | Path = "Multi-Labelled_Smiles_Odors_dataset.parquet",
    fragrance_path: str | Path = "fragrance_dataset.parquet",
    catalog_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    assistant = MaterialPaletteAssistant(
        forward_artifact=forward_artifact,
        molecule_path=molecule_path,
        fragrance_path=fragrance_path,
        catalog_path=catalog_path,
    )
    return assistant.recommend(
        accords=accords, exclude_accords=exclude_accords, **kwargs
    )
