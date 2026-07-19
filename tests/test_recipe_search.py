from __future__ import annotations

import numpy as np
import pandas as pd

from odor_prediction.accord_triggers import HybridBreakdown
from odor_prediction.cli import build_parser
from odor_prediction.recipe_search import NotePyramid, RecipeSearcher


def test_mixture_recipe_parser_accepts_excluded_accords():
    arguments = build_parser().parse_args(
        [
            "mixture-recipe",
            "--accords",
            "woody, floral",
            "--exclude-accords",
            "smoky:2, leather",
            "--gender",
            "unisex",
        ]
    )

    assert arguments.exclude_accords == "smoky:2, leather"
    assert arguments.gender == "unisex"


def test_excluded_accord_probability_reduces_recipe_objective():
    searcher = RecipeSearcher.__new__(RecipeSearcher)
    searcher.accord_index = {"woody": 0, "smoky": 1}
    pyramid = NotePyramid(top=["bergamot"], base=["cedar"])
    low_smoke = HybridBreakdown(
        final=np.asarray([0.8, 0.1]),
        chemistry=np.asarray([0.8, 0.1]),
        name_boost=np.zeros(2),
        source=["chemistry", "chemistry"],
    )
    high_smoke = HybridBreakdown(
        final=np.asarray([0.8, 0.9]),
        chemistry=np.asarray([0.8, 0.9]),
        name_boost=np.zeros(2),
        source=["chemistry", "chemistry"],
    )

    low_smoke_score = searcher.objective_score(
        low_smoke,
        ["woody"],
        {"woody": 1.0},
        ["smoky"],
        {"smoky": 1.0},
        pyramid,
    )
    high_smoke_score = searcher.objective_score(
        high_smoke,
        ["woody"],
        {"woody": 1.0},
        ["smoky"],
        {"smoky": 1.0},
        pyramid,
    )

    assert np.isclose(low_smoke_score, 0.72)
    assert np.isclose(high_smoke_score, 0.08)
    assert low_smoke_score > high_smoke_score


def test_reference_retrieval_filters_and_reports_gender():
    searcher = RecipeSearcher.__new__(RecipeSearcher)
    searcher.fragrances = pd.DataFrame(
        [
            {
                "Perfume": "For Her",
                "Brand": "Example",
                "Gender": "women",
                "Rating Value": "4.2",
                "Rating Count": 10,
                "Top": "rose",
                "Middle": "jasmine",
                "Base": "vanilla",
                "mainaccord1": "floral",
                "mainaccord2": "rose",
                "mainaccord3": None,
                "mainaccord4": None,
                "mainaccord5": None,
            },
            {
                "Perfume": "Shared",
                "Brand": "Example",
                "Gender": "unisex",
                "Rating Value": "4.1",
                "Rating Count": 12,
                "Top": "bergamot",
                "Middle": "rose",
                "Base": "musk",
                "mainaccord1": "floral",
                "mainaccord2": "musky",
                "mainaccord3": None,
                "mainaccord4": None,
                "mainaccord5": None,
            },
        ]
    )

    references = searcher.retrieve_references(["floral"], gender="unisex")

    assert [row["perfume"] for row in references] == ["Shared"]
    assert references[0]["gender"] == "unisex"
