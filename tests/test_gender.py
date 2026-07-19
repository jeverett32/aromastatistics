from __future__ import annotations

import pandas as pd
import pytest

from odor_prediction.gender import (
    GenderAssessment,
    GenderEvidenceModel,
    gender_conditioned_score,
    normalize_gender,
)


def _gender_frame() -> pd.DataFrame:
    rows = []
    for gender, top, middle, base in (
        ("women", "bergamot", "rose", "vanilla"),
        ("men", "bergamot", "lavender", "cedar"),
        ("unisex", "saffron", "oud", "agarwood (oud)"),
    ):
        rows.extend(
            {
                "Gender": gender,
                "Top": top,
                "Middle": middle,
                "Base": base,
            }
            for _ in range(12)
        )
    return pd.DataFrame(rows)


def test_gender_evidence_uses_note_positions_and_reports_support():
    model = GenderEvidenceModel.from_fragrances(_gender_frame())

    assessment = model.assess(
        [("top", "bergamot"), ("middle", "rose"), ("base", "vanilla")]
    )

    assert assessment.predicted == "women"
    assert assessment.probabilities["women"] > 0.9
    assert assessment.evidence_features == 3
    assert assessment.total_features == 3
    assert assessment.evidence_support == 48


def test_gender_evidence_backs_off_for_unseen_notes():
    model = GenderEvidenceModel.from_fragrances(_gender_frame())

    assessment = model.assess([("top", "invented note")])

    assert assessment.evidence_features == 0
    assert assessment.total_features == 1
    assert sum(assessment.probabilities.values()) == pytest.approx(1.0)


def test_requested_gender_changes_ranking_without_replacing_objective():
    women_fit = GenderAssessment(
        predicted="women",
        probabilities={"men": 0.05, "women": 0.90, "unisex": 0.05},
        evidence_features=3,
        total_features=3,
        evidence_support=100,
    )
    men_fit = GenderAssessment(
        predicted="men",
        probabilities={"men": 0.90, "women": 0.05, "unisex": 0.05},
        evidence_features=3,
        total_features=3,
        evidence_support=100,
    )

    assert gender_conditioned_score(0.8, women_fit, "women") > (
        gender_conditioned_score(0.8, men_fit, "women")
    )
    assert gender_conditioned_score(0.8, women_fit, None) == pytest.approx(0.8)


def test_gender_values_are_strictly_normalized():
    assert normalize_gender(" Women ") == "women"
    with pytest.raises(ValueError, match="Unknown gender"):
        normalize_gender("feminine")
