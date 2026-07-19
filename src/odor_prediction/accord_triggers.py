"""Accord-trigger ontology and hybrid probability boosts.

The single-molecule dataset lacks many Fragrantica accords as odor labels, so
note->SMILES bags collapse them into broad chemistry. This module restores a
direct note->accord signal and exposes chemistry vs name-boost separately.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np

# Patterns matched as whole words / substrings against lowercased note text.
# Values are Fragrantica main-accord names (must match mixture vocabulary).
ACCORD_TRIGGER_PATTERNS: dict[str, tuple[str, ...]] = {
    "oud": (
        "oud",
        "agarwood",
        "akigalawood",
        "guaiac",
        "cypriol",
        "nagarmotha",
    ),
    "patchouli": ("patchouli", "clearwood"),
    "leather": ("leather", "suede", "birch tar", "cade", "safraleine"),
    "tobacco": ("tobacco", "tobacco leaf", "tabac"),
    "vanilla": ("vanilla", "vanille"),
    "amber": ("amber", "ambergris", "ambroxan", "amberwood", "labdanum"),
    "musky": ("musk", "ambrette", "cashmeran"),
    "sandalwood": ("sandalwood", "sandalowood"),
    "vetiver": ("vetiver", "vetyver"),
    "rose": ("rose",),
    "lavender": ("lavender",),
    "iris": ("iris", "orris"),
    "coffee": ("coffee",),
    "cacao": ("cacao", "cocoa"),
    "coconut": ("coconut",),
    "aldehydic": ("aldehyde",),
    "smoky": ("smoke", "birch tar", "cade", "incense"),
    "animalic": ("civet", "castoreum", "hyrax", "costus"),
    "aquatic": (
        "calone",
        "aquatic",
        "sea",
        "marine",
        "ocean",
        "seaweed",
        "sea salt",
        "sea water",
        "water notes",
        "watery",
        "watermelon",
        "ozonic",
        "ambroxan",
    ),
    "ozonic": (
        "ozonic",
        "calone",
        "ozone",
        "air",
        "sea",
        "marine",
        "ambroxan",
    ),
    "marine": (
        "marine",
        "sea",
        "ocean",
        "seaweed",
        "sea salt",
        "sea water",
        "calone",
    ),
}

# Accords that need an explicit family note before chemistry alone is trusted.
ANCHOR_REQUIRED_ACCORDS = frozenset({"aquatic", "ozonic", "marine"})

# Notes that must not sit in the top of the pyramid (volatility / reality check).
HEAVY_NOTE_PATTERNS: tuple[str, ...] = (
    "oud",
    "agarwood",
    "akigalawood",
    "guaiac",
    "cypriol",
    "nagarmotha",
    "musk",
    "ambrette",
    "amber",
    "ambergris",
    "ambroxan",
    "amberwood",
    "labdanum",
    "vanilla",
    "vanille",
    "sandalwood",
    "patchouli",
    "clearwood",
    "vetiver",
    "vetyver",
    "tonka",
    "benzoin",
    "myrrh",
    "olibanum",
    "frankincense",
    "castoreum",
    "civet",
    "leather",
    "suede",
    "safraleine",
    "isobutyl",
    "tobacco",
    "tabac",
    "oakmoss",
    "oak moss",
)

_TRIGGER_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "rose": ("rosemary", "rosewood", "tuberose"),
    "ozonic": ("mountain air",),  # avoid nonsense fuzzy leftovers
}

NAME_ONLY_CHEM_THRESHOLD = 0.05
NAME_ONLY_CAP = 0.35


@dataclass(frozen=True)
class HybridBreakdown:
    """Per-accord scoring components after hybrid boost."""

    final: np.ndarray
    chemistry: np.ndarray
    name_boost: np.ndarray
    source: list[str]  # chemistry | name-only | hybrid | unanchored


def _normalize_note(note: str) -> str:
    return re.sub(r"\s+", " ", note.lower().strip())


def note_matches_pattern(note: str, pattern: str) -> bool:
    text = f" {_normalize_note(note)} "
    token = pattern.lower().strip()
    if " " in token:
        return token in text
    return bool(re.search(rf"(?:^|[\s\-]){re.escape(token)}(?:$|[\s\-])", text))


def is_heavy_note(note: str) -> bool:
    return any(note_matches_pattern(note, pattern) for pattern in HEAVY_NOTE_PATTERNS)


def allowed_positions_for_note(note: str) -> tuple[str, ...]:
    """Hard position constraint: heavy materials never go in top."""
    if is_heavy_note(note):
        return ("middle", "base")
    return ("top", "middle", "base")


def trigger_evidence(notes: Iterable[str]) -> dict[str, float]:
    """Return accord -> evidence in [0, 1] from note names present."""
    notes = [_normalize_note(n) for n in notes if n]
    evidence: dict[str, float] = {}
    for accord, patterns in ACCORD_TRIGGER_PATTERNS.items():
        hits = 0
        for note in notes:
            excluded = _TRIGGER_EXCLUSIONS.get(accord, ())
            if any(ex in note for ex in excluded):
                continue
            if any(note_matches_pattern(note, pattern) for pattern in patterns):
                hits += 1
        if hits:
            evidence[accord] = float(min(0.95, 0.55 + 0.15 * (hits - 1)))
    return evidence


def family_notes_present(accord: str, notes: Iterable[str]) -> bool:
    patterns = ACCORD_TRIGGER_PATTERNS.get(accord, ())
    if not patterns:
        return False
    return any(
        note_matches_pattern(note, pattern)
        for note in notes
        for pattern in patterns
        if not any(
            ex in _normalize_note(note)
            for ex in _TRIGGER_EXCLUSIONS.get(accord, ())
        )
    )


def apply_hybrid_boost(
    probabilities: np.ndarray,
    vocabulary: list[str] | tuple[str, ...],
    notes: Iterable[str],
    blend: float = 1.0,
) -> HybridBreakdown:
    """Boost accord probabilities and return chemistry / name-boost breakdown.

    When chemistry is near zero, name-only contribution is capped at
    ``NAME_ONLY_CAP`` so lexical hits are not mistaken for blend confidence.
    """
    chemistry = np.asarray(probabilities, dtype=np.float64).copy()
    final = chemistry.copy()
    name_boost = np.zeros_like(chemistry)
    source = ["chemistry"] * len(vocabulary)
    note_list = list(notes)
    evidence = trigger_evidence(note_list)
    index = {name: i for i, name in enumerate(vocabulary)}

    for accord, strength in evidence.items():
        if accord not in index:
            continue
        i = index[accord]
        e = float(np.clip(strength * blend, 0.0, 0.95))
        chem = float(chemistry[i])
        if chem < NAME_ONLY_CHEM_THRESHOLD:
            boost = min(NAME_ONLY_CAP, e * 0.65)
            final[i] = max(chem, boost)
            name_boost[i] = float(final[i] - chem)
            source[i] = "name-only"
        else:
            mixed = chem + (1.0 - chem) * e * 0.85
            final[i] = max(mixed, chem)
            name_boost[i] = float(max(0.0, final[i] - chem))
            source[i] = "hybrid" if name_boost[i] > 1e-6 else "chemistry"

    for accord in ANCHOR_REQUIRED_ACCORDS:
        if accord not in index:
            continue
        i = index[accord]
        if family_notes_present(accord, note_list):
            continue
        # Chemistry-only aquatic/ozonic without anchoring notes is untrusted.
        if chemistry[i] >= 0.15 and name_boost[i] < 1e-6:
            source[i] = "unanchored"

    return HybridBreakdown(
        final=np.clip(final, 0.0, 1.0).astype(np.float32),
        chemistry=np.clip(chemistry, 0.0, 1.0).astype(np.float32),
        name_boost=np.clip(name_boost, 0.0, 1.0).astype(np.float32),
        source=source,
    )


def oud_family_notes() -> tuple[str, ...]:
    """Canonical oud-adjacent note names for proposal injection."""
    return (
        "agarwood (oud)",
        "oud",
        "akigalawood",
        "guaiac wood",
        "cypriol oil or nagarmotha",
        "indian oud",
        "cambodian oud",
        "laotian oud",
        "thailand oud",
        "white oud",
    )


def aquatic_family_notes() -> tuple[str, ...]:
    return (
        "calone",
        "sea notes",
        "marine notes",
        "sea salt",
        "sea water",
        "seaweed",
        "water notes",
        "ozonic notes",
        "ambroxan",
    )
