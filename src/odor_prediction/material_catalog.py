"""Versioned, concrete perfumery-material catalog and validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from odor_prediction.accord_triggers import allowed_positions_for_note
from odor_prediction.formulation import NoteMapper

CATALOG_RESOURCE = "catalogs/perfumery_materials.v1.json"
POSITIONS = frozenset({"top", "middle", "base"})
KINDS = frozenset({"natural", "aroma_chemical"})
ROLES = frozenset(
    {"lift", "modifier", "bridge", "heart", "body", "base", "fixative", "diffuser"}
)
ROOT_KEYS = frozenset({"catalog_version", "prediction_basis", "materials"})
MATERIAL_KEYS = frozenset(
    {
        "id",
        "name",
        "kind",
        "model_note",
        "positions",
        "roles",
        "effect_tags",
        "tradeoff_tags",
        "substitution_ids",
        "provenance",
    }
)
FORBIDDEN_KEYS = frozenset(
    {
        "amount",
        "concentration",
        "dosage",
        "maximum",
        "minimum",
        "parts",
        "percentage",
        "percent",
        "usage",
        "usage_range",
    }
)
GENERIC_NAMES = frozenset(
    {
        "amber",
        "aquatic",
        "aromatic",
        "citrus",
        "floral",
        "fresh",
        "fruity",
        "green",
        "marine",
        "musk",
        "musky",
        "ozonic",
        "powdery",
        "smoky",
        "sweet",
        "woody",
    }
)


@dataclass(frozen=True)
class Material:
    id: str
    name: str
    kind: str
    model_note: str
    positions: tuple[str, ...]
    roles: tuple[str, ...]
    effect_tags: tuple[str, ...]
    tradeoff_tags: tuple[str, ...]
    substitution_ids: tuple[str, ...]
    provenance: str


@dataclass(frozen=True)
class MaterialCatalog:
    version: str
    prediction_basis: str
    materials: tuple[Material, ...]

    @property
    def by_id(self) -> dict[str, Material]:
        return {material.id: material for material in self.materials}


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Catalog field {field!r} must be a non-empty string")
    return value.strip()


def _require_string_list(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Catalog field {field!r} must be a non-empty list")
    values = tuple(_require_string(item, field) for item in value)
    if len(values) != len(set(values)):
        raise ValueError(f"Catalog field {field!r} contains duplicates")
    return values


def _is_generic_name(name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9 ]+", " ", name.lower())
    normalized = " ".join(normalized.split())
    return (
        normalized in GENERIC_NAMES
        or normalized.endswith(" notes")
        or normalized.endswith(" accord")
        or normalized.endswith(" accords")
    )


def validate_material_catalog(payload: Any) -> MaterialCatalog:
    """Validate authored catalog structure without loading model artifacts."""
    if not isinstance(payload, dict):
        raise ValueError("Material catalog must be a JSON object")
    unknown_root = set(payload) - ROOT_KEYS
    if unknown_root:
        raise ValueError(f"Unknown catalog fields: {sorted(unknown_root)}")
    missing_root = ROOT_KEYS - set(payload)
    if missing_root:
        raise ValueError(f"Missing catalog fields: {sorted(missing_root)}")

    version = _require_string(payload["catalog_version"], "catalog_version")
    prediction_basis = _require_string(
        payload["prediction_basis"], "prediction_basis"
    )
    rows = payload["materials"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Catalog materials must be a non-empty list")

    materials: list[Material] = []
    ids: set[str] = set()
    names: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every catalog material must be an object")
        forbidden = set(row) & FORBIDDEN_KEYS
        if forbidden:
            raise ValueError(f"Dosage fields are not supported: {sorted(forbidden)}")
        unknown = set(row) - MATERIAL_KEYS
        missing = MATERIAL_KEYS - set(row)
        if unknown:
            raise ValueError(f"Unknown material fields: {sorted(unknown)}")
        if missing:
            raise ValueError(f"Missing material fields: {sorted(missing)}")

        material_id = _require_string(row["id"], "id")
        if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", material_id):
            raise ValueError(f"Invalid material id: {material_id!r}")
        name = _require_string(row["name"], "name")
        if _is_generic_name(name):
            raise ValueError(f"Generic descriptor is not a material: {name!r}")
        normalized_name = name.casefold()
        if material_id in ids or normalized_name in names:
            raise ValueError(f"Duplicate material id or name: {material_id!r}")
        ids.add(material_id)
        names.add(normalized_name)

        kind = _require_string(row["kind"], "kind")
        if kind not in KINDS:
            raise ValueError(f"Unknown material kind for {material_id}: {kind}")
        model_note = _require_string(row["model_note"], "model_note")
        positions = _require_string_list(row["positions"], "positions")
        if not set(positions) <= POSITIONS:
            raise ValueError(f"Invalid positions for {material_id}: {positions}")
        if not set(positions) <= set(allowed_positions_for_note(model_note)):
            raise ValueError(
                f"Positions conflict with note constraints for {material_id}"
            )
        roles = _require_string_list(row["roles"], "roles")
        if not set(roles) <= ROLES:
            raise ValueError(f"Invalid roles for {material_id}: {roles}")

        materials.append(
            Material(
                id=material_id,
                name=name,
                kind=kind,
                model_note=model_note,
                positions=positions,
                roles=roles,
                effect_tags=_require_string_list(row["effect_tags"], "effect_tags"),
                tradeoff_tags=_require_string_list(
                    row["tradeoff_tags"], "tradeoff_tags"
                ),
                substitution_ids=_require_string_list(
                    row["substitution_ids"], "substitution_ids"
                ),
                provenance=_require_string(row["provenance"], "provenance"),
            )
        )

    for material in materials:
        missing_substitutions = set(material.substitution_ids) - ids
        if missing_substitutions:
            raise ValueError(
                f"Unknown substitutions for {material.id}: "
                f"{sorted(missing_substitutions)}"
            )
        if material.id in material.substitution_ids:
            raise ValueError(f"Material {material.id} substitutes itself")
    return MaterialCatalog(version, prediction_basis, tuple(materials))


def validate_catalog_model_support(
    catalog: MaterialCatalog,
    mapper: NoteMapper,
    accord_vocabulary: list[str] | tuple[str, ...],
) -> None:
    """Require deterministic model proxies and supported accord metadata."""
    accord_set = set(accord_vocabulary)
    for material in catalog.materials:
        match = mapper.match_note(material.model_note)
        if match.method not in {"exact", "synonym", "family"}:
            raise ValueError(
                f"Material {material.id} has unsupported {match.method} proxy "
                f"{material.model_note!r}"
            )
        if not mapper.note_to_smiles(material.model_note, max_per_note=8):
            raise ValueError(f"Material {material.id} has no molecular candidates")
        unsupported_tags = (
            set(material.effect_tags) | set(material.tradeoff_tags)
        ) - accord_set
        if unsupported_tags:
            raise ValueError(
                f"Material {material.id} uses unsupported accords: "
                f"{sorted(unsupported_tags)}"
            )


def load_material_catalog(path: str | Path | None = None) -> MaterialCatalog:
    if path is None:
        text = files("odor_prediction").joinpath(CATALOG_RESOURCE).read_text(
            encoding="utf-8"
        )
    else:
        text = Path(path).read_text(encoding="utf-8")
    return validate_material_catalog(json.loads(text))
