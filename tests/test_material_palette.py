from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from odor_prediction.accord_triggers import HybridBreakdown
from odor_prediction.cli import build_parser
from odor_prediction.gender import GenderEvidenceModel
from odor_prediction.material_catalog import load_material_catalog
from odor_prediction.material_palette import (
    MaterialPaletteAssistant,
    PaletteItem,
    _PaletteBeam,
    chemistry_objective,
    probability_deltas,
    resolve_accords,
)


def test_material_palette_parser_contract():
    arguments = build_parser().parse_args(
        [
            "material-palette",
            "--accords",
            "woody:2, fresh",
            "--exclude-accords",
            "sweet",
            "--palette-size",
            "5",
            "--gender",
            "men",
        ]
    )

    assert arguments.palette_size == 5
    assert arguments.exclude_accords == "sweet"
    assert arguments.catalog is None
    assert arguments.gender == "men"


def test_chemistry_objective_rewards_targets_and_predicted_absence():
    target, absence, objective = chemistry_objective(
        np.asarray([0.8, 0.2]),
        {"woody": 0, "sweet": 1},
        ["woody"],
        {"woody": 1.0},
        ["sweet"],
        {"sweet": 1.0},
    )

    assert target == pytest.approx(0.8)
    assert absence == pytest.approx(0.8)
    assert objective == pytest.approx(0.64)


def test_probability_deltas_are_comparison_minus_baseline():
    deltas = probability_deltas(
        np.asarray([0.8, 0.3]),
        np.asarray([0.5, 0.4]),
        ["woody", "sweet"],
    )

    assert deltas == pytest.approx({"woody": -0.3, "sweet": 0.1})


def _fake_assistant() -> MaterialPaletteAssistant:
    assistant = MaterialPaletteAssistant.__new__(MaterialPaletteAssistant)
    assistant.catalog = load_material_catalog()
    assistant.vocabulary = ["woody", "fresh", "sweet"]
    assistant.accord_index = {"woody": 0, "fresh": 1, "sweet": 2}
    assistant.forward_artifact = "fake.joblib"
    assistant.gender_model = GenderEvidenceModel.from_fragrances(
        pd.DataFrame(
            [
                {
                    "Gender": gender,
                    "Top": top,
                    "Middle": middle,
                    "Base": base,
                }
                for gender, top, middle, base in (
                    ("men", "lemon", "lavender", "cedar"),
                    ("women", "bergamot", "rose", "vanilla"),
                    ("unisex", "bergamot", "jasmine", "iso e super"),
                )
                for _ in range(6)
            ]
        )
    )
    contributions = {
        "cedarwood_oil": np.asarray([0.65, 0.05, 0.05]),
        "bergamot_oil": np.asarray([0.05, 0.70, 0.05]),
        "iso_e_super": np.asarray([0.55, 0.10, 0.05]),
        "lemon_oil": np.asarray([0.02, 0.55, 0.03]),
    }

    def score(items):
        chemistry = np.asarray([0.05, 0.05, 0.05])
        for item in items:
            chemistry += contributions.get(
                item.material_id, np.asarray([0.02, 0.02, 0.02])
            )
        chemistry = np.clip(chemistry, 0.0, 1.0)
        return HybridBreakdown(
            final=chemistry.copy(),
            chemistry=chemistry,
            name_boost=np.zeros(3),
            source=["chemistry"] * 3,
        )

    assistant.score_palette = score
    return assistant


def test_remove_and_add_comparisons_use_presence_absence_deltas():
    assistant = _fake_assistant()
    items = (
        PaletteItem("bergamot_oil", "top"),
        PaletteItem("cedarwood_oil", "base"),
    )
    candidates = [
        assistant.catalog.by_id["bergamot_oil"],
        assistant.catalog.by_id["cedarwood_oil"],
        assistant.catalog.by_id["iso_e_super"],
    ]
    result = assistant._describe_palette(
        _PaletteBeam(items, 0.0),
        candidates,
        ["woody", "fresh"],
        {"woody": 1.0, "fresh": 1.0},
        ["sweet"],
        {"sweet": 1.0},
        top_k=3,
        add_comparisons=1,
    )

    cedar_removal = next(
        row
        for row in result["comparisons"]["remove"]
        if row["material_id"] == "cedarwood_oil"
    )
    assert cedar_removal["interpretation"] == "without_minus_baseline"
    assert cedar_removal["target_chemistry_deltas"]["woody"] == pytest.approx(-0.65)
    cedar = next(
        row for row in result["materials"] if row["id"] == "cedarwood_oil"
    )
    assert cedar["predicted_target_contributions"]["woody"] == pytest.approx(0.65)
    assert cedar["curated_substitution_ids"]
    assert result["comparisons"]["add"][0]["material_id"] == "iso_e_super"
    assert result["comparisons"]["add"][0]["objective_delta"] > 0


def test_fake_palette_search_is_deterministic_and_catalog_only():
    assistant = _fake_assistant()

    first = assistant.recommend(
        "woody, fresh",
        "sweet",
        palette_size=2,
        n_palettes=1,
        beam_width=4,
        candidate_limit=4,
        add_comparisons=1,
    )
    second = assistant.recommend(
        "woody, fresh",
        "sweet",
        palette_size=2,
        n_palettes=1,
        beam_width=4,
        candidate_limit=4,
        add_comparisons=1,
    )

    assert first == second
    assert first["requested_gender"] is None
    assert first["palettes"][0]["gender"]["predicted"] in {
        "men",
        "women",
        "unisex",
    }
    assert first["palettes"][0]["ranking_score"] == pytest.approx(
        first["palettes"][0]["objective_score"]
    )
    catalog_ids = set(assistant.catalog.by_id)
    output_ids = {
        material["id"]
        for palette in first["palettes"]
        for material in palette["materials"]
    }
    assert output_ids <= catalog_ids
    encoded = json.dumps(first).lower()
    assert '"percentage"' not in encoded
    assert '"usage_range"' not in encoded


def test_gender_conditioned_palette_reports_requested_fit():
    assistant = _fake_assistant()

    result = assistant.recommend(
        "woody, fresh",
        "sweet",
        gender="men",
        palette_size=2,
        n_palettes=1,
        beam_width=4,
        candidate_limit=4,
        add_comparisons=1,
    )

    assert result["requested_gender"] == "men"
    assert result["palettes"][0]["gender"]["requested"] == "men"
    assert 0.0 < result["palettes"][0]["ranking_score"] <= 1.0


def test_resolve_accords_rejects_confusing_weights():
    with pytest.raises(ValueError, match="positive"):
        resolve_accords("woody:0", ["woody"])
