from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

SMILES_COLUMN = "nonStereoSMILES"
LEAKAGE_COLUMN = "descriptors"
NON_TARGET_COLUMNS = {SMILES_COLUMN, LEAKAGE_COLUMN, "row_id"}


@dataclass(frozen=True)
class MoleculeDataset:
    frame: pd.DataFrame
    target_names: tuple[str, ...]

    @property
    def smiles(self) -> list[str]:
        return self.frame[SMILES_COLUMN].tolist()

    @property
    def targets(self) -> np.ndarray:
        return self.frame.loc[:, self.target_names].to_numpy(dtype=np.float32)


def load_dataset(path: str | Path) -> MoleculeDataset:
    """Load and validate the parquet without exposing descriptor leakage."""
    frame = pd.read_parquet(path).reset_index(drop=True)
    required = {SMILES_COLUMN, LEAKAGE_COLUMN}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    target_names = tuple(c for c in frame.columns if c not in NON_TARGET_COLUMNS)
    if not target_names:
        raise ValueError("No target columns found")
    if frame[[SMILES_COLUMN, *target_names]].isna().any().any():
        raise ValueError("SMILES and target columns must not contain nulls")

    values = frame.loc[:, target_names].to_numpy()
    unique = set(np.unique(values).tolist())
    if not unique.issubset({0, 1}):
        raise ValueError(f"Targets must be binary 0/1; found {sorted(unique)}")

    invalid = [i for i, value in enumerate(frame[SMILES_COLUMN]) if Chem.MolFromSmiles(value) is None]
    if invalid:
        raise ValueError(f"RDKit could not parse {len(invalid)} SMILES; first rows: {invalid[:10]}")

    frame.insert(0, "row_id", np.arange(len(frame), dtype=np.int64))
    return MoleculeDataset(frame=frame, target_names=target_names)


def molecule_identity_keys(smiles: str) -> dict[str, str]:
    """Return identities used to prevent standardized-form leakage."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    def canonical(candidate: Chem.Mol) -> str:
        return Chem.MolToSmiles(candidate, canonical=True, isomericSmiles=False)

    return {
        "canonical": canonical(mol),
        "fragment_parent": canonical(rdMolStandardize.FragmentParent(mol)),
        "charge_parent": canonical(rdMolStandardize.ChargeParent(mol)),
        "tautomer_parent": canonical(rdMolStandardize.TautomerParent(mol)),
    }


def _collision_summary(keys: list[str], targets: np.ndarray) -> dict[str, int]:
    groups: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        groups.setdefault(key, []).append(index)

    duplicate_groups = 0
    rows_in_groups = 0
    conflicting_groups = 0
    conflicting_rows = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        duplicate_groups += 1
        rows_in_groups += len(indices)
        if np.unique(targets[indices], axis=0).shape[0] > 1:
            conflicting_groups += 1
            conflicting_rows += len(indices)
    return {
        "duplicate_groups": duplicate_groups,
        "rows_in_duplicate_groups": rows_in_groups,
        "conflicting_groups": conflicting_groups,
        "conflicting_rows": conflicting_rows,
    }


def audit_dataset(dataset: MoleculeDataset) -> dict[str, Any]:
    frame = dataset.frame
    targets = dataset.targets.astype(np.int64)
    identities = [molecule_identity_keys(s) for s in dataset.smiles]
    molecules = [Chem.MolFromSmiles(s) for s in dataset.smiles]

    expected_descriptor_tokens = [
        {name for name, active in zip(dataset.target_names, row, strict=True) if active}
        for row in targets
    ]
    observed_descriptor_tokens = [
        set(value.split(";")) if value else set()
        for value in frame[LEAKAGE_COLUMN]
    ]
    descriptor_mismatches = sum(
        observed != expected
        for observed, expected in zip(
            observed_descriptor_tokens, expected_descriptor_tokens, strict=True
        )
    )

    disconnected = [len(Chem.GetMolFrags(mol)) for mol in molecules]
    carbon_free = sum(not any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()) for mol in molecules)
    charged = sum(any(atom.GetFormalCharge() for atom in mol.GetAtoms()) for mol in molecules)
    odorless_conflicts = 0
    if "odorless" in dataset.target_names:
        odorless_index = dataset.target_names.index("odorless")
        odorless_conflicts = int(((targets[:, odorless_index] == 1) & (targets.sum(axis=1) > 1)).sum())

    supports = targets.sum(axis=0)
    identity_audit = {
        kind: _collision_summary([item[kind] for item in identities], targets)
        for kind in identities[0]
    }
    return {
        "rows": len(frame),
        "targets": len(dataset.target_names),
        "total_positives": int(targets.sum()),
        "label_cardinality": {
            "mean": float(targets.sum(axis=1).mean()),
            "median": float(np.median(targets.sum(axis=1))),
            "maximum": int(targets.sum(axis=1).max()),
        },
        "label_support": {
            "minimum": int(supports.min()),
            "median": float(np.median(supports)),
            "maximum": int(supports.max()),
            "below_50": int((supports < 50).sum()),
            "per_label": {
                name: int(value)
                for name, value in zip(dataset.target_names, supports, strict=True)
            },
        },
        "descriptor_target_mismatches": descriptor_mismatches,
        "odorless_conflicts": odorless_conflicts,
        "disconnected_molecules": int(sum(count > 1 for count in disconnected)),
        "maximum_components": int(max(disconnected)),
        "carbon_free_molecules": int(carbon_free),
        "molecules_with_charged_atoms": int(charged),
        "identity_collisions": identity_audit,
        "assumptions": {
            "zero_targets_are_negatives": True,
            "stereochemistry_available": False,
            "concentration_available": False,
            "descriptor_column_is_feature": False,
        },
    }
