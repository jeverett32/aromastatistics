from __future__ import annotations

import copy
import json
from importlib.resources import files

import joblib
import pandas as pd
import pytest

from odor_prediction.formulation import NoteMapper
from odor_prediction.material_catalog import (
    CATALOG_RESOURCE,
    load_material_catalog,
    validate_catalog_model_support,
    validate_material_catalog,
)


def _catalog_payload() -> dict:
    return json.loads(
        files("odor_prediction").joinpath(CATALOG_RESOURCE).read_text(encoding="utf-8")
    )


def test_packaged_material_catalog_is_concrete_and_has_no_dosage_fields():
    catalog = load_material_catalog()
    encoded = json.dumps(_catalog_payload()).lower()

    assert len(catalog.materials) >= 30
    assert all(not material.name.lower().endswith(" notes") for material in catalog.materials)
    assert '"percentage"' not in encoded
    assert '"usage_range"' not in encoded
    assert len(catalog.by_id) == len(catalog.materials)


def test_catalog_rejects_generic_material_names_and_unknown_fields():
    generic = _catalog_payload()
    generic["materials"][0]["name"] = "Woody Notes"
    with pytest.raises(ValueError, match="Generic descriptor"):
        validate_material_catalog(generic)

    unknown = _catalog_payload()
    unknown["materials"][0]["percentage"] = 10
    with pytest.raises(ValueError, match="Dosage fields"):
        validate_material_catalog(unknown)


def test_catalog_rejects_broken_substitution_reference():
    payload = copy.deepcopy(_catalog_payload())
    payload["materials"][0]["substitution_ids"] = ["missing_material"]

    with pytest.raises(ValueError, match="Unknown substitutions"):
        validate_material_catalog(payload)


def test_packaged_catalog_proxies_are_supported_by_current_model():
    catalog = load_material_catalog()
    molecules = pd.read_parquet("Multi-Labelled_Smiles_Odors_dataset.parquet")
    mapper = NoteMapper.from_molecules(molecules)
    checkpoint = joblib.load("artifacts/mixture-accords/model.joblib")

    validate_catalog_model_support(catalog, mapper, checkpoint["vocabulary"])
