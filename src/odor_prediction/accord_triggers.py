"""Accord-trigger ontology and hybrid probability boosts.

The single-molecule dataset has no ``oud`` (etc.) odor label, so note->SMILES
bags collapse rare Fragrantica accords into broad chemistry (``woody``). This
module restores a direct note->accord signal used when scoring pyramids.
"""

from __future__ import annotations

import re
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
    "leather": ("leather", "suede", "birch tar", "cade"),
    "tobacco": ("tobacco",),
    "vanilla": ("vanilla", "vanille"),
    "amber": ("amber", "ambergris", "ambroxan", "amberwood", "labdanum"),
    "musky": ("musk", "ambrette", "cashmeran"),
    "sandalwood": ("sandalwood", "sandalowood"),
    "vetiver": ("vetiver", "vetyver"),
    "rose": ("rose",),  # exclusions handled below
    "lavender": ("lavender",),
    "iris": ("iris", "orris"),
    "coffee": ("coffee",),
    "cacao": ("cacao", "cocoa"),
    "coconut": ("coconut",),
    "aldehydic": ("aldehyde",),
    "smoky": ("smoke", "birch tar", "cade", "incense"),
    "animalic": ("civet", "castoreum", "hyrax", "costus"),
}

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
    "tobacco",
    "oakmoss",
    "oak moss",
)

_TRIGGER_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "rose": ("rosemary", "rosewood", "tuberose"),
}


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
            if any(ex in note for ex in excluded) and accord == "rose":
                continue
            if any(note_matches_pattern(note, pattern) for pattern in patterns):
                hits += 1
        if hits:
            # Diminishing returns for stacking many family synonyms.
            evidence[accord] = float(min(0.95, 0.55 + 0.15 * (hits - 1)))
    return evidence


def apply_hybrid_boost(
    probabilities: np.ndarray,
    vocabulary: list[str] | tuple[str, ...],
    notes: Iterable[str],
    blend: float = 1.0,
) -> np.ndarray:
    """Boost accord probabilities using note-name triggers.

    ``p <- max(p, evidence * blend)`` then soft mix so chemistry signal remains:
    ``p <- p + (1 - p) * evidence * 0.85 * blend``.
    """
    boosted = np.asarray(probabilities, dtype=np.float64).copy()
    evidence = trigger_evidence(notes)
    if not evidence:
        return boosted.astype(np.float32)
    index = {name: i for i, name in enumerate(vocabulary)}
    for accord, strength in evidence.items():
        if accord not in index:
            continue
        i = index[accord]
        e = float(np.clip(strength * blend, 0.0, 0.95))
        p = float(boosted[i])
        boosted[i] = p + (1.0 - p) * e * 0.85
        boosted[i] = max(boosted[i], e * 0.75)
    return np.clip(boosted, 0.0, 1.0).astype(np.float32)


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
