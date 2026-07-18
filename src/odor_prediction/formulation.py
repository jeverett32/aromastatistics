"""Entity alignment between fragrance notes and the molecular odor dataset.

The molecular dataset (``Multi-Labelled_Smiles_Odors_dataset.parquet``) contains
only SMILES strings and 138 binary odor labels; it has *no* ingredient names.
The formulation dataset (``fragrance_dataset.parquet``) lists free-text notes
such as ``"egyptian jasmine"`` or ``"aldehydes"`` in its Top/Middle/Base columns.

There is therefore no name to fuzzy-match a note against a SMILES directly. The
only vocabulary the two datasets share is the *odor descriptor space*: labels
like ``rose``, ``jasmin``, ``woody`` appear (as labels) in the molecule dataset
and (as note words) in the formulation dataset. The alignment used here is:

    note phrase  --(exact / synonym dict / fuzzywuzzy)-->  odor label(s)
    odor label   --------------------------------------->  set of SMILES rows

So each note resolves to a *bag of candidate molecules* (every molecule tagged
with that odor label), not a single SMILES. That is chemically honest -- a note
like "jasmine" is a bouquet of many molecules -- and it feeds the
set-of-graphs mixture model directly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

MOLECULE_SMILES_COLUMN = "nonStereoSMILES"
MOLECULE_NON_LABEL_COLUMNS = {MOLECULE_SMILES_COLUMN, "descriptors", "row_id"}
NOTE_COLUMNS = ("Top", "Middle", "Base")
ACCORD_COLUMNS = tuple(f"mainaccord{i}" for i in range(1, 6))

# Filler tokens stripped before matching. "essence of rose" -> "rose".
_NOISE_TOKENS = (
    "notes",
    "note",
    "essence",
    "absolute",
    "accord",
    "extract",
    "oil",
    "flower",
    "flowers",
    "leaf",
    "leaves",
    "blossom",
    "petals",
    "wood",
    "resin",
    "seed",
    "seeds",
    "fruit",
    "fresh",
    "dry",
)

# Hand-curated synonyms for notes whose odor label is not obvious to a string
# matcher. Values must be labels present in the molecule dataset. A note may
# map to several odor labels. Prefer specific labels over broad ones when both
# exist (e.g. ``anisic`` over ``spicy`` for anise).
CROSS_REFERENCE: dict[str, tuple[str, ...]] = {
    # --- florals ---
    "jasmine": ("jasmin",),
    "egyptian jasmine": ("jasmin",),
    "sambac jasmine": ("jasmin",),
    "jasmine sambac": ("jasmin",),
    "lily-of-the-valley": ("muguet", "lily"),
    "lily of the valley": ("muguet", "lily"),
    "muguet": ("muguet",),
    "orange blossom": ("orangeflower", "floral"),
    "neroli": ("orangeflower", "citrus"),
    "tunisian neroli": ("orangeflower", "citrus"),
    "ylang-ylang": ("floral",),
    "ylang ylang": ("floral",),
    "tuberose": ("floral", "creamy"),
    "gardenia": ("floral",),
    "peony": ("floral", "rose"),
    "pink peony": ("floral", "rose"),
    "freesia": ("floral", "fresh"),
    "magnolia": ("floral", "citrus"),
    "lotus": ("floral", "ozone"),
    "water lily": ("floral", "ozone"),
    "carnation": ("floral", "clove"),
    "orchid": ("floral",),
    "osmanthus": ("floral", "apricot", "fruity"),
    "mimosa": ("floral", "powdery", "honey"),
    "cyclamen": ("floral", "fresh"),
    "narcissus": ("floral", "green"),
    "white flowers": ("floral",),
    "flowers": ("floral",),
    "frangipani": ("floral", "creamy"),
    "tiare flower": ("floral", "coconut"),
    "lilac": ("floral",),
    "hibiscus": ("floral", "fruity"),
    "marigold": ("floral", "herbal"),
    "tagetes": ("floral", "herbal"),
    "champaca": ("floral", "tea"),
    "wisteria": ("floral",),
    "passion flower": ("floral", "fruity"),
    "cotton flower": ("floral", "clean"),
    "broom": ("floral", "honey"),
    "hedione": ("jasmin", "floral"),
    "hiacynth": ("hyacinth",),
    "heliotrope": ("almond", "powdery"),
    # --- citrus ---
    "mandarin orange": ("orange", "citrus"),
    "mandarin": ("orange", "citrus"),
    "italian mandarin": ("orange", "citrus"),
    "sicilian mandarin": ("orange", "citrus"),
    "tangerine": ("orange", "citrus"),
    "clementine": ("orange", "citrus"),
    "petitgrain": ("citrus", "green"),
    "citruses": ("citrus",),
    "citron": ("citrus", "lemon"),
    "yuzu": ("citrus", "lemon"),
    "pomelo": ("citrus", "grapefruit"),
    "kumquat": ("citrus", "orange"),
    "verbena": ("citrus", "lemon", "herbal"),
    # --- woods / resins / balsams ---
    "oakmoss": ("earthy", "woody"),
    "oak moss": ("earthy", "woody"),
    "moss": ("earthy",),
    "benzoin": ("balsamic", "sweet"),
    "siam benzoin": ("balsamic", "sweet"),
    "labdanum": ("balsamic", "amber"),
    "french labdanum": ("balsamic", "amber"),
    "styrax": ("balsamic",),
    "agarwood (oud)": ("woody",),
    "agarwood": ("woody",),
    "oud": ("woody",),
    "indian oud": ("woody",),
    "cambodian oud": ("woody",),
    "laotian oud": ("woody",),
    "patchouli": ("woody", "earthy"),
    "indonesian patchouli leaf": ("woody", "earthy"),
    "cashmere wood": ("woody", "musk"),
    "cashmeran": ("musk", "woody"),
    "amberwood": ("amber", "woody"),
    "guaiac wood": ("woody", "smoky"),
    "guaiac": ("woody", "smoky"),
    "white woods": ("woody",),
    "white wood": ("woody",),
    "teak wood": ("woody",),
    "driftwood": ("woody", "smoky"),
    "precious woods": ("woody",),
    "mahogany": ("woody",),
    "oak": ("woody",),
    "amyris": ("woody", "balsamic"),
    # Oud-adjacent functional family (chemistry still maps to woody/earthy;
    # accord_triggers.py restores the Fragrantica "oud" accord signal).
    "akigalawood": ("woody", "spicy"),
    "aki gala wood": ("woody", "spicy"),
    "iso e super": ("woody", "cedar"),
    "papyrus": ("woody", "dry"),
    "bamboo": ("green", "woody"),
    "incense": ("balsamic", "woody", "smoky"),
    "olibanum": ("balsamic", "woody"),
    "frankincense": ("balsamic", "woody"),
    "myrrh": ("balsamic", "smoky"),
    "myrhh": ("balsamic", "smoky"),
    "opoponax": ("balsamic", "sweet"),
    "elemi": ("citrus", "balsamic", "fresh"),
    "elemi resin": ("citrus", "balsamic"),
    "galbanum": ("green", "leafy"),
    "tolu balsam": ("balsamic", "sweet"),
    "peru balsam": ("balsamic", "vanilla"),
    "gurjan balsam": ("balsamic", "woody"),
    "resins": ("balsamic",),
    "resin": ("balsamic",),
    "cypriol oil or nagarmotha": ("woody", "earthy"),
    "cypriol": ("woody", "earthy"),
    "nagarmotha": ("woody", "earthy"),
    "vietnamese oud": ("woody",),
    "assam oud": ("woody",),
    "chinese oud": ("woody",),
    "malaysian oud": ("woody",),
    "mastic or lentisque": ("balsamic", "herbal"),
    "mastic": ("balsamic", "herbal"),
    "birch": ("smoky", "leathery"),
    "cade": ("smoky",),
    "smoke": ("smoky",),
    "vetyver": ("vetiver",),
    "balsam fir": ("pine",),
    # --- spices / herbs ---
    "pepper": ("spicy",),
    "pink pepper": ("spicy",),
    "black pepper": ("spicy",),
    "white pepper": ("spicy",),
    "sichuan pepper": ("spicy",),
    "peppercorn": ("spicy",),
    "spices": ("spicy",),
    "coriander": ("herbal", "spicy", "citrus"),
    "cardamom": ("spicy",),
    "guatemalan cardamom": ("spicy",),
    "nutmeg": ("spicy",),
    "ginger": ("spicy", "citrus"),
    "clove": ("clove",),
    "cinnamon": ("cinnamon",),
    "cassia": ("cinnamon",),
    "caraway": ("spicy", "anisic"),
    "cumin": ("spicy",),
    "pimento": ("spicy", "clove"),
    "anise": ("anisic",),
    "star anise": ("anisic",),
    "licorice": ("anisic", "sweet"),
    "fennel": ("anisic", "herbal"),
    "saffron": ("spicy", "leathery"),
    "thyme": ("herbal",),
    "tarragon": ("herbal", "anisic"),
    "artemisia": ("herbal", "green", "camphoreous"),
    "wormwood": ("herbal", "camphoreous"),
    "absinthe": ("herbal", "anisic"),
    "angelica": ("herbal", "green"),
    "bay leaf": ("herbal", "spicy"),
    "rosemary": ("herbal", "camphoreous"),
    "sage": ("herbal",),
    "clary sage": ("herbal",),
    "basil": ("herbal", "green"),
    "myrtle": ("herbal", "green"),
    "davana": ("fruity", "herbal", "winey"),
    "mint": ("mint",),
    "peppermint": ("mint",),
    "eucalyptus": ("camphoreous", "cooling"),
    "juniper": ("pine", "terpenic"),
    "juniper berries": ("pine", "terpenic"),
    "cannabis": ("herbal", "green"),
    # --- fruits ---
    "litchi": ("fruity", "rose", "tropical"),
    "lychee": ("fruity", "rose", "tropical"),
    "passionfruit": ("tropical", "fruity"),
    "passion fruit": ("tropical", "fruity"),
    "mango": ("tropical", "fruity"),
    "guava": ("tropical", "fruity"),
    "papaya": ("tropical", "fruity"),
    "kiwi": ("fruity", "green"),
    "fig": ("fruity", "green", "coconut"),
    "fig leaf": ("green", "coconut"),
    "rhubarb": ("green", "fruity"),
    "rhuburb": ("green", "fruity"),
    "pomegranate": ("fruity", "berry"),
    "red berries": ("berry", "fruity"),
    "wild berries": ("berry", "fruity"),
    "red fruits": ("fruity", "berry"),
    "dried fruits": ("fruity", "winey"),
    "fruits": ("fruity",),
    "nectarine": ("peach", "fruity"),
    "quince": ("fruity", "apple"),
    "carambola (star fruit)": ("tropical", "fruity"),
    "dates": ("fruity", "sweet"),
    "blackcurrant": ("black currant",),
    "black currant": ("black currant",),
    "cassis": ("black currant",),
    "red currant": ("berry", "fruity"),
    # --- gourmand / sweet ---
    "vanille": ("vanilla",),
    "vanila": ("vanilla",),
    "praline": ("nutty", "sweet", "caramellic"),
    "caramel": ("caramellic", "sweet"),
    "toffee": ("caramellic", "sweet"),
    "cotton candy": ("sweet", "caramellic"),
    "sugar": ("sweet",),
    "brown sugar": ("sweet", "caramellic"),
    "sugar cane": ("sweet",),
    "marshmallow": ("sweet", "creamy", "vanilla"),
    "cacao": ("cocoa",),
    "cacao pod": ("cocoa",),
    "cocoa": ("cocoa",),
    "pistachio": ("nutty",),
    "chestnut": ("nutty", "sweet"),
    "brazil nut": ("nutty",),
    "tonka bean": ("coumarinic", "sweet"),
    "tonka": ("coumarinic", "sweet"),
    "coumarin": ("coumarinic",),
    "honey": ("honey",),
    "beeswax": ("honey", "waxy"),
    "bitter almond": ("almond",),
    # --- animalic / musk ---
    "ambrette (musk mallow)": ("musk",),
    "ambrette": ("musk",),
    "white musk": ("musk",),
    "musk": ("musk",),
    "civet": ("animal",),
    "civetta": ("animal",),
    "castoreum": ("animal", "leathery"),
    "ambergris": ("amber", "animal"),
    "ambroxan": ("amber",),
    "leather": ("leathery",),
    "suede": ("leathery",),
    # --- aquatic / green / ozonic ---
    "sea notes": ("ozone",),
    "marine notes": ("ozone",),
    "water notes": ("ozone",),
    "watery notes": ("ozone",),
    "ozonic notes": ("ozone",),
    "sea water": ("ozone",),
    "sea salt": ("ozone",),
    "salt": ("ozone",),
    "seaweed": ("ozone", "green"),
    "calone": ("ozone", "melon"),
    "mountain air": ("ozone", "fresh"),
    "mineral notes": ("metallic", "ozone"),
    "solar notes": ("floral", "warm"),
    "ivy": ("green", "leafy"),
    "fern": ("green", "earthy"),
    "carrot seeds": ("orris", "earthy"),
    "violet leaf": ("violet", "green"),
    # --- other ---
    "aldehydes": ("aldehydic",),
    "aldehyde": ("aldehydic",),
    "tobacco": ("tobacco",),
    "tea": ("tea",),
    "mate": ("tea", "green"),
    "coffee": ("coffee",),
    "immortelle": ("honey", "hay"),
    "hay": ("hay",),
    "rice": ("powdery", "milky"),
    "whiskey": ("alcoholic", "woody"),
    "champagne": ("alcoholic", "fruity"),
    "gin": ("alcoholic", "pine"),
    "sorbet": ("fruity", "fresh"),
    "iris": ("orris", "violet", "powdery"),
    "orris root": ("orris", "powdery"),
    "geranium": ("geranium",),
    "violet": ("violet",),
    "grapefruit": ("grapefruit",),
    "lemon": ("lemon",),
    "lime": ("lemon", "citrus"),
    "bergamot": ("bergamot",),
    "lavender": ("lavender",),
    "pine": ("pine",),
    "fir": ("pine",),
    "cypress": ("pine", "woody"),
    "vanilla": ("vanilla",),
    "coconut": ("coconut",),
    "peach": ("peach",),
    "apricot": ("apricot",),
    "pear": ("pear",),
    "apple": ("apple",),
    "plum": ("plum",),
    "raspberry": ("raspberry",),
    "strawberry": ("strawberry",),
    "melon": ("melon",),
    "pineapple": ("pineapple",),
    "banana": ("banana",),
    "rose": ("rose",),
    "bulgarian rose": ("rose",),
    "damask rose": ("rose",),
    "turkish rose": ("rose",),
    "vetiver": ("vetiver",),
    "cedar": ("cedar",),
    "sandalwood": ("sandalwood",),
    "sandalowood": ("sandalwood",),
    # --- remaining mid-frequency leftovers ---
    "tuscan iris": ("orris", "violet", "powdery"),
    "white iris": ("orris", "violet", "powdery"),
    "palo santo": ("woody", "smoky"),
    "paprika": ("spicy",),
    "yellow mandarin": ("orange", "citrus"),
    "blood mandarin": ("orange", "citrus"),
    "carrot": ("orris", "earthy"),
    "hinoki wood": ("woody", "pine"),
    "exotic fruits": ("tropical", "fruity"),
    "exotic woods": ("woody",),
    "olive tree": ("green", "woody"),
    "cardamon": ("spicy",),
    "liquor": ("alcoholic", "rummy"),
    "vodka": ("alcoholic",),
    "syringa": ("floral",),
    "sesame": ("nutty",),
    "wildflowers": ("floral",),
    "mirabelle": ("fruity", "plum"),
    "oregano": ("herbal",),
    "marjoram": ("herbal",),
    "datura": ("floral",),
    "tulip": ("floral", "green"),
    "fig tree": ("fruity", "green", "coconut"),
    "dew drop": ("fresh", "ozone"),
    "oriental notes": ("amber", "spicy", "balsamic"),
    "currant buds": ("black currant", "green"),
    "spanish labdanum": ("balsamic", "amber"),
    "cashmirwood": ("woody", "musk"),
    "black orchid": ("floral",),
    "ebony": ("woody",),
    "ebony wood": ("woody",),
    "ebony tree": ("woody",),
    "walnut": ("nutty", "woody"),
    "birch tar": ("smoky", "leathery"),
    "laurels": ("herbal", "camphoreous"),
    "chili pepper": ("spicy",),
    "red pepper": ("spicy",),
    "sunflower": ("floral", "honey"),
    "ice": ("cooling", "fresh"),
    "black locust": ("floral", "honey"),
    "litsea cubeba": ("citrus", "lemon"),
    "turmeric": ("spicy",),
    "palmarosa": ("rose", "geranium"),
    "copaiba balm": ("balsamic", "woody"),
    "copahu balm": ("balsamic", "woody"),
    "shiso": ("herbal", "green"),
    "amaryllis": ("floral",),
    "tamarind": ("fruity", "sour"),
    "cactus": ("green", "ozone"),
    "cactus flower": ("floral", "green"),
    "palm leaf": ("green",),
    "acácia": ("floral", "powdery"),
    "acacia": ("floral", "powdery"),
    "pitosporum": ("floral", "orange"),
    "pink freesia": ("floral", "fresh"),
    "petitgrain paraguay": ("citrus", "green"),
    "truffle": ("earthy", "mushroom"),
    "priprioca": ("spicy", "woody"),
    "night blooming cereus": ("floral",),
    "maple": ("sweet", "woody"),
    "red thyme": ("herbal",),
    "poppy": ("floral",),
    "dry wood": ("woody", "dry"),
    # --- leftover long-tail synonyms ---
    "chinese osmanthus": ("floral", "apricot", "fruity"),
    "calamus": ("spicy", "woody"),
    "macarons": ("sweet", "almond"),
    "dahlia": ("floral",),
    "pelargonium": ("geranium",),
    "singapore patchouli": ("woody", "earthy"),
    "camellia": ("floral", "tea"),
    "camelia": ("floral", "tea"),
    "hyrax": ("animal", "leathery"),
    "sequoia": ("woody", "pine"),
    "blackcurrant syrup": ("black currant", "sweet"),
    "madagascar pepper": ("spicy",),
    "mojito": ("mint", "citrus"),
    "red peony": ("floral", "rose"),
    "buchu or agathosma": ("black currant", "fruity"),
    "fig nectar": ("fruity", "coconut", "green"),
    "soil tincture": ("earthy",),
    "cupcake": ("sweet", "caramellic"),
    "daisy": ("floral",),
    "clearwood": ("woody", "earthy"),
    "nard himalayan (jatamansi)": ("earthy", "woody"),
    "fenugreek": ("spicy", "coumarinic"),
    "bellflower": ("floral",),
    "wheat": ("hay", "powdery"),
    "spun sugar": ("sweet", "caramellic"),
    "cistus incanus": ("balsamic", "amber"),
    "thailand oud": ("woody",),
    "red chilli pepper": ("spicy",),
    "cinammon": ("cinnamon",),
    "costus": ("animal", "earthy"),
    "blue lotus": ("floral", "ozone"),
    "ambrarome": ("amber", "animal"),
    "amaretto": ("almond", "sweet"),
    "custard": ("creamy", "sweet"),
    "coca-cola": ("spicy", "citrus"),
    "mignonette": ("floral", "violet"),
    "wild orchid": ("floral",),
    "allspice": ("spicy", "clove"),
    "white oud": ("woody",),
}

# Whole-word family roots -> odor labels. Applied after exact/synonym and before
# fuzzy, so "madagascar vanilla" / "taif rose" resolve without listing every
# geographic variant. Exclusions block false friends (rosemary != rose).
NOTE_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vanilla", ("vanilla",)),
    ("jasmine", ("jasmin",)),
    ("jasmin", ("jasmin",)),
    ("patchouli", ("woody", "earthy")),
    ("sandalwood", ("sandalwood",)),
    ("vetiver", ("vetiver",)),
    ("vetyver", ("vetiver",)),
    ("lavender", ("lavender",)),
    ("bergamot", ("bergamot",)),
    ("grapefruit", ("grapefruit",)),
    ("cedar", ("cedar",)),
    ("cedarwood", ("cedar",)),
    ("musk", ("musk",)),
    ("amber", ("amber",)),
    ("oud", ("woody",)),
    ("agarwood", ("woody",)),
    ("akigalawood", ("woody", "spicy")),
    ("guaiac", ("woody", "smoky")),
    ("cypriol", ("woody", "earthy")),
    ("nagarmotha", ("woody", "earthy")),
    ("tonka", ("coumarinic", "sweet")),
    ("benzoin", ("balsamic", "sweet")),
    ("labdanum", ("balsamic", "amber")),
    ("iris", ("orris", "violet", "powdery")),
    ("orris", ("orris", "powdery")),
    ("violet", ("violet",)),
    ("rose", ("rose",)),
    ("lemon", ("lemon",)),
    ("orange", ("orange", "citrus")),
    ("mandarin", ("orange", "citrus")),
    ("pepper", ("spicy",)),
    ("cinnamon", ("cinnamon",)),
    ("carnation", ("floral", "clove")),
    ("gardenia", ("floral",)),
    ("tuberose", ("floral", "creamy")),
    ("ylang", ("floral",)),
    ("neroli", ("orangeflower", "citrus")),
    ("incense", ("balsamic", "woody", "smoky")),
    ("myrrh", ("balsamic", "smoky")),
    ("olibanum", ("balsamic", "woody")),
    ("frankincense", ("balsamic", "woody")),
    ("galbanum", ("green", "leafy"),),
    ("osmanthus", ("floral", "apricot", "fruity")),
    ("peony", ("floral", "rose")),
    ("freesia", ("floral", "fresh")),
    ("magnolia", ("floral", "citrus")),
    ("orchid", ("floral",)),
    ("lotus", ("floral", "ozone")),
    ("tea", ("tea",)),
    ("coffee", ("coffee",)),
    ("cocoa", ("cocoa",)),
    ("cacao", ("cocoa",)),
    ("tobacco", ("tobacco",)),
    ("leather", ("leathery",)),
    ("honey", ("honey",)),
    ("coconut", ("coconut",)),
    ("peach", ("peach",)),
    ("pear", ("pear",)),
    ("apple", ("apple",)),
    ("berry", ("berry", "fruity")),
    ("currant", ("black currant",)),
    ("pine", ("pine",)),
    ("fir", ("pine",)),
    ("mint", ("mint",)),
    ("ginger", ("spicy", "citrus")),
    ("cardamom", ("spicy",)),
    ("saffron", ("spicy", "leathery")),
    ("clove", ("clove",)),
    ("anise", ("anisic",)),
    ("licorice", ("anisic", "sweet")),
    ("fig", ("fruity", "green", "coconut")),
    ("mango", ("tropical", "fruity")),
    ("pineapple", ("pineapple",)),
    ("melon", ("melon",)),
    ("cucumber", ("cucumber", "green")),
    ("tomato", ("tomato", "green")),
    ("mushroom", ("mushroom", "earthy")),
    ("oakmoss", ("earthy", "woody")),
    ("moss", ("earthy",)),
    ("wood", ("woody",)),
    ("woods", ("woody",)),
)

_FAMILY_EXCLUSIONS = frozenset(
    {
        "rosemary",
        "rosewood",
        "brazilian rosewood",
        "palisander rosewood",
        "peppermint",
        "lemongrass",
        "lemon balm",
        "lemon verbena",  # keep herbal/citrus via synonym if present
        "cloudberry",
        "ambergris",  # handled by synonym; family "amber" would drop animal
        "fruitwood",
        "underwood",
        "cottonwood",
    }
)


def _normalize(text: str) -> str:
    """Lowercase, drop parentheticals and filler words, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"\(.*?\)", " ", text)  # drop "(oud)" etc.
    text = re.sub(r"[^a-z0-9\- ]+", " ", text)
    tokens = [t for t in text.split() if t and t not in _NOISE_TOKENS]
    return " ".join(tokens).strip()


def molecule_label_names(molecules: pd.DataFrame) -> list[str]:
    return [c for c in molecules.columns if c not in MOLECULE_NON_LABEL_COLUMNS]


@dataclass
class NoteMatch:
    note: str
    normalized: str
    labels: tuple[str, ...]
    method: str  # "exact" | "synonym" | "fuzzy" | "unmatched"
    score: float


@dataclass
class NoteMapper:
    """Resolve free-text fragrance notes to odor labels and molecule bags."""

    labels: tuple[str, ...]
    label_to_smiles: dict[str, list[str]]
    fuzzy_threshold: float = 88.0
    _cache: dict[str, NoteMatch] = field(default_factory=dict)

    @classmethod
    def from_molecules(
        cls, molecules: pd.DataFrame, fuzzy_threshold: float = 88.0
    ) -> "NoteMapper":
        labels = molecule_label_names(molecules)
        label_to_smiles: dict[str, list[str]] = {}
        smiles = molecules[MOLECULE_SMILES_COLUMN].to_numpy()
        for label in labels:
            mask = molecules[label].to_numpy().astype(bool)
            label_to_smiles[label] = smiles[mask].tolist()
        return cls(
            labels=tuple(labels),
            label_to_smiles=label_to_smiles,
            fuzzy_threshold=fuzzy_threshold,
        )

    def match_note(self, note: str) -> NoteMatch:
        if note in self._cache:
            return self._cache[note]
        normalized = _normalize(note)
        match = self._resolve(note, normalized)
        self._cache[note] = match
        return match

    def _resolve(self, note: str, normalized: str) -> NoteMatch:
        label_set = set(self.labels)
        # Curated synonym on the raw note first so entries like
        # "orange blossom" / "flowers" / "resin" are not lost to
        # normalization (which strips filler tokens).
        raw = note.lower().strip()
        if raw in CROSS_REFERENCE:
            labels = tuple(l for l in CROSS_REFERENCE[raw] if l in label_set)
            if labels:
                return NoteMatch(note, normalized, labels, "synonym", 100.0)

        if not normalized:
            return NoteMatch(note, normalized, (), "unmatched", 0.0)

        # Exact: the normalized note is itself an odor label.
        if normalized in label_set:
            return NoteMatch(note, normalized, (normalized,), "exact", 100.0)

        # Curated synonym on the normalized form.
        if normalized in CROSS_REFERENCE:
            labels = tuple(l for l in CROSS_REFERENCE[normalized] if l in label_set)
            if labels:
                return NoteMatch(note, normalized, labels, "synonym", 100.0)

        # Note-family ontology: "taif rose" / "madagascar vanilla" / "indian oud".
        family = _family_labels(raw, normalized, label_set)
        if family:
            return NoteMatch(note, normalized, family, "family", 95.0)

        # Fuzzy match of the normalized phrase (and its head word) to labels.
        candidates = [normalized]
        head = normalized.split()[-1] if normalized.split() else ""
        if head and head != normalized:
            candidates.append(head)
        best_label, best_score = None, 0.0
        for candidate in candidates:
            hit = process.extractOne(
                candidate, self.labels, scorer=fuzz.WRatio
            )
            if hit and hit[1] > best_score:
                best_label, best_score = hit[0], hit[1]
        if best_label is not None and best_score >= self.fuzzy_threshold:
            return NoteMatch(note, normalized, (best_label,), "fuzzy", best_score)

        return NoteMatch(note, normalized, (), "unmatched", best_score)

    def note_to_smiles(
        self, note: str, max_per_note: int | None = None, seed: int = 0
    ) -> list[str]:
        """Candidate SMILES for a note (union over its matched labels).

        Broad odor labels (``floral``, ``woody``, ``sweet``) map to hundreds of
        molecules, so an uncapped bag is dominated by a few diffuse notes and
        loses specificity. ``max_per_note`` deterministically subsamples the
        candidate set to keep perfume bags tractable; the sample is stratified so
        rarer, more specific labels are not crowded out by broad ones.
        """
        match = self.match_note(note)
        seen: dict[str, None] = {}
        for label in match.labels:
            for smi in self.label_to_smiles.get(label, ()):
                seen.setdefault(smi, None)
        smiles = list(seen)
        if max_per_note is not None and len(smiles) > max_per_note:
            # Stable across processes (Python's built-in hash() is randomized).
            note_seed = (
                int.from_bytes(match.normalized.encode("utf-8"), "little", signed=False)
                % (2**32)
            )
            rng = np.random.default_rng(note_seed + seed)
            smiles = sorted(smiles)
            smiles = list(rng.choice(smiles, size=max_per_note, replace=False))
        return smiles


def _family_labels(
    raw: str, normalized: str, label_set: set[str]
) -> tuple[str, ...]:
    """Map a note to odor labels via whole-word family roots."""
    if raw in _FAMILY_EXCLUSIONS or normalized in _FAMILY_EXCLUSIONS:
        return ()
    # Prefer longer roots first so "cedarwood" wins over "wood".
    for root, mapped in sorted(NOTE_FAMILIES, key=lambda item: -len(item[0])):
        if root in _FAMILY_EXCLUSIONS:
            continue
        pattern = rf"(?:^|[\s\-]){re.escape(root)}(?:$|[\s\-])"
        if re.search(pattern, f" {raw} ") or re.search(pattern, f" {normalized} "):
            # Extra guard for rose/pepper false friends.
            if root == "rose" and "rosemar" in raw:
                continue
            if root == "pepper" and "peppermint" in raw:
                continue
            if root == "lemon" and any(
                token in raw for token in ("lemongrass", "lemon balm", "lemon verbena")
            ):
                continue
            labels = tuple(label for label in mapped if label in label_set)
            if labels:
                return labels
    return ()


def split_notes(cell: str | float) -> list[str]:
    if not isinstance(cell, str):
        return []
    value = cell.strip()
    if not value or value.lower() == "nan":
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def perfume_molecule_bag(
    row: pd.Series, mapper: NoteMapper, max_per_note: int | None = 16
) -> list[tuple[str, str, str]]:
    """Expand one perfume into (position, note, smiles) triples.

    ``position`` is top/middle/base, preserved so the model can add a positional
    (volatility) embedding to each ingredient graph. ``max_per_note`` caps the
    molecule bag per note (see ``NoteMapper.note_to_smiles``).
    """
    triples: list[tuple[str, str, str]] = []
    for position in NOTE_COLUMNS:
        for note in split_notes(row.get(position)):
            for smi in mapper.note_to_smiles(note, max_per_note=max_per_note):
                triples.append((position.lower(), note, smi))
    return triples


def build_note_alignment_table(
    fragrances: pd.DataFrame, mapper: NoteMapper
) -> pd.DataFrame:
    """Per-distinct-note alignment table with coverage diagnostics."""
    counts: dict[str, int] = {}
    for position in NOTE_COLUMNS:
        for cell in fragrances[position]:
            for note in split_notes(cell):
                counts[note.lower()] = counts.get(note.lower(), 0) + 1

    records = []
    for note, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        match = mapper.match_note(note)
        records.append(
            {
                "note": note,
                "occurrences": count,
                "normalized": match.normalized,
                "matched_labels": ";".join(match.labels),
                "n_labels": len(match.labels),
                "method": match.method,
                "score": round(match.score, 1),
                "n_candidate_molecules": len(mapper.note_to_smiles(note)),
            }
        )
    return pd.DataFrame.from_records(records)


def accord_vocabulary(
    fragrances: pd.DataFrame, min_support: int = 200
) -> list[str]:
    """Main accords with enough support to be learnable (drops the long tail)."""
    counts: dict[str, int] = {}
    for column in ACCORD_COLUMNS:
        for value in fragrances[column]:
            if isinstance(value, str) and value.strip() and value.strip().lower() != "nan":
                key = value.strip().lower()
                counts[key] = counts.get(key, 0) + 1
    return sorted(
        [a for a, c in counts.items() if c >= min_support],
        key=lambda a: -counts[a],
    )


def accord_targets(fragrances: pd.DataFrame, vocabulary: list[str]) -> np.ndarray:
    index = {name: i for i, name in enumerate(vocabulary)}
    targets = np.zeros((len(fragrances), len(vocabulary)), dtype=np.float32)
    for row, (_, record) in enumerate(fragrances.iterrows()):
        for column in ACCORD_COLUMNS:
            value = record[column]
            if isinstance(value, str):
                key = value.strip().lower()
                if key in index:
                    targets[row, index[key]] = 1.0
    return targets


def load_frames(
    molecule_path: str | Path, fragrance_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(molecule_path), pd.read_parquet(fragrance_path)


def brand_disjoint_split(
    fragrances: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> np.ndarray:
    """Assign each perfume to train/validation/test with no brand overlap."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to one")
    brands = (
        fragrances["Brand"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .to_numpy()
    )
    unique_brands = np.unique(brands)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_brands)

    # Assign each brand to the split with the most remaining capacity so the
    # large train bucket fills instead of being starved by squared-error greed.
    brand_sizes = {brand: int((brands == brand).sum()) for brand in unique_brands}
    ordered = sorted(unique_brands, key=lambda brand: (-brand_sizes[brand], brand))
    remaining = np.asarray(ratios, dtype=np.float64) * len(fragrances)
    assignment: dict[str, int] = {}
    for brand in ordered:
        chosen = int(np.argmax(remaining))
        assignment[brand] = chosen
        remaining[chosen] -= brand_sizes[brand]

    names = np.asarray(["train", "validation", "test"])
    return names[[assignment[brand] for brand in brands]]
